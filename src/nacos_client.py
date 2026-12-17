# -*- coding: utf-8 -*-
"""Nacos 接入：AES-256-GCM 密文密码解密、服务注册/反注册、业务配置中心与热更新。

基于公司算法服务化模板（``nacos-sdk-python==1.0.0``）：
- 注册：``add_naming_instance(..., heartbeat_interval=5)``，SDK 内部自动维持 5 秒心跳；
- 密码：支持 ``ENC:v1:`` 前缀的 AES-256-GCM 密文自动解密（绝不打印明文密码）；
- 配置：``get_config`` 首次拉取 + ``add_config_watcher`` 热更新，扁平 ``key=value`` 合并到
  :data:`config.DEFAULT_REMOTE_CONFIG`。
"""
from __future__ import annotations

import logging
import socket
import threading
from typing import Any, Callable, Dict, List, Optional

from . import config
from .crypto_utils import decrypt_if_needed, is_encrypted_value

logger = logging.getLogger(__name__)


class NacosRegistry:
    """Nacos 客户端封装：进程级单例。"""

    def __init__(self) -> None:
        self.client = None
        self.registered = False
        self._config: Dict[str, str] = dict(config.DEFAULT_REMOTE_CONFIG)
        self._config_lock = threading.Lock()
        self._listeners: List[Callable[[Dict[str, str]], None]] = []

    # ------------------------------------------------------------------
    # 初始化 / 注册 / 反注册
    # ------------------------------------------------------------------
    def _resolve_nacos_password(self) -> Optional[str]:
        raw_pwd = config.NACOS_PASSWORD
        if not raw_pwd:
            return None
        if is_encrypted_value(raw_pwd):
            plain = decrypt_if_needed(
                raw_pwd,
                config.DEPLOYMENT_NAME,
                config.DEPLOYMENT_PROJECT_UID,
                config.AUTH_KEY,
            )
            logger.info("Nacos 密码已通过 AES-256-GCM (ENC:v1) 解密完成")
            return plain
        return raw_pwd

    def init(self) -> None:
        """解密 Nacos 密码、建立连接并首次拉取业务配置。"""
        import nacos

        password = self._resolve_nacos_password()
        self.client = nacos.NacosClient(
            server_addresses=config.NACOS_IPADDR,
            namespace=config.NACOS_NAMESPACE,
            username=config.NACOS_USERNAME,
            password=password,
        )
        logger.info(
            "Nacos 客户端已初始化：server=%s namespace=%s",
            config.NACOS_IPADDR,
            config.NACOS_NAMESPACE or "public",
        )
        self._load_remote_config()

    def register(self) -> None:
        """把本服务注册到 Nacos。"""
        ip = config.SERVICE_IP or _detect_local_ip()
        ok = self.client.add_naming_instance(
            config.SERVICE_NAME,
            ip,
            config.SERVICE_PORT,
            cluster_name=config.NACOS_CLUSTER,
            heartbeat_interval=config.NACOS_HEARTBEAT_INTERVAL,
        )
        self.registered = bool(ok)
        logger.info(
            "Nacos 服务注册：%s %s:%d (cluster=%s) -> %s",
            config.SERVICE_NAME,
            ip,
            config.SERVICE_PORT,
            config.NACOS_CLUSTER,
            "成功" if ok else "失败",
        )

    def deregister(self) -> None:
        """服务下线时反注册，避免残留脏实例。"""
        if not (self.client and self.registered):
            return
        ip = config.SERVICE_IP or _detect_local_ip()
        try:
            self.client.remove_naming_instance(
                config.SERVICE_NAME,
                ip,
                config.SERVICE_PORT,
                cluster_name=config.NACOS_CLUSTER,
            )
            self.registered = False
            logger.info("Nacos 服务反注册：%s %s:%d", config.SERVICE_NAME, ip, config.SERVICE_PORT)
        except Exception:
            logger.exception("Nacos 反注册失败")

    # ------------------------------------------------------------------
    # 配置中心
    # ------------------------------------------------------------------
    def get_remote_config(self) -> Dict[str, str]:
        """返回当前业务配置快照拷贝（线程安全）。"""
        with self._config_lock:
            return dict(self._config)

    def add_listener(self, cb: Callable[[Dict[str, str]], None]) -> None:
        """注册配置变更监听器（参数为合并后的完整配置字典）。"""
        self._listeners.append(cb)

    def _load_remote_config(self) -> None:
        """首次拉取并注册热更新 watcher；失败保留默认配置。"""
        try:
            content = self.client.get_config(
                config.NACOS_CONFIG_DATA_ID,
                config.NACOS_GROUP,
            )
            if content:
                self._apply_config(content)
                logger.info(
                    "Nacos 业务配置已加载：data_id=%s group=%s",
                    config.NACOS_CONFIG_DATA_ID,
                    config.NACOS_GROUP,
                )
            else:
                logger.warning(
                    "Nacos 配置 %s 为空，使用内置默认配置",
                    config.NACOS_CONFIG_DATA_ID,
                )
            self.client.add_config_watcher(
                config.NACOS_CONFIG_DATA_ID,
                config.NACOS_GROUP,
                self._on_config_change,
            )
        except Exception:
            logger.exception("拉取 Nacos 业务配置失败，使用内置默认配置")

    def _on_config_change(self, params: Dict[str, Any]) -> None:
        """配置热更新回调（SDK 传入 dict，含 content 键）。"""
        content = (params or {}).get("content") or ""
        try:
            new_config = self._apply_config(content)
            safe_log = {
                k: ("***" if "password" in k.lower() or "key" in k.lower() or "secret" in k.lower() else v)
                for k, v in new_config.items()
            }
            logger.info("Nacos 业务配置已热更新：%s", safe_log)
        except Exception:
            logger.exception("Nacos 业务配置热更新失败，保留旧配置")
            return
        for cb in self._listeners:
            try:
                cb(new_config)
            except Exception:
                logger.exception("配置变更监听器 %s 执行失败", cb)

    def _apply_config(self, content: str) -> Dict[str, str]:
        """解析扁平 key=value 内容并覆盖默认值，返回合并后的完整配置。"""
        merged = dict(config.DEFAULT_REMOTE_CONFIG)
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, value = line.partition("=")
            if not sep:
                logger.warning("忽略无法解析的配置行：%s", line)
                continue
            merged[key.strip()] = value.strip()
        with self._config_lock:
            self._config = merged
        return merged


def _detect_local_ip() -> str:
    """探测本机可路由 IP（UDP connect 不产生外网流量）。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return socket.gethostbyname(socket.gethostname())
    finally:
        s.close()


# 进程级单例
registry = NacosRegistry()
