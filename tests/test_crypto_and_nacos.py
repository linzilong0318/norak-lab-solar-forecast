# -*- coding: utf-8 -*-
"""AES-256-GCM (ENC:v1) 密码解密与 Nacos 客户端单元测试。"""
from __future__ import annotations

import base64
import hashlib
import os
import sys
import types
from unittest.mock import MagicMock

import pytest

from src import config
from src.crypto_utils import (
    CryptoError,
    ENC_PREFIX,
    decrypt_aes256_gcm,
    decrypt_if_needed,
    derive_aes256_key,
)
from src.nacos_client import NacosRegistry


def _encrypt_v1(plaintext: str, dep_name: str, proj_uid: str, auth_key: str) -> str:
    """按企业加密协议生成 ENC:v1:<Base64(12B nonce || ct || 16B tag)> 测试向量。"""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    key = hashlib.sha256(f"{dep_name}{proj_uid}{auth_key}".encode("utf-8")).digest()
    nonce = os.urandom(12)
    ct_and_tag = AESGCM(key).encrypt(nonce, plaintext.encode("utf-8"), b"")
    return ENC_PREFIX + base64.b64encode(nonce + ct_and_tag).decode("ascii")


def test_derive_key_exact_sha256_no_separator():
    key = derive_aes256_key("solar-svc", "proj-001", "secret-auth-key")
    expected = hashlib.sha256(b"solar-svcproj-001secret-auth-key").digest()
    assert len(key) == 32
    assert key == expected


def test_aes256_gcm_roundtrip_and_tamper_detection():
    dep, proj, ak = "norak-solar", "uid-998877", "k3y!@#2026"
    secret = "Nacos#Pass_2026!中文"
    enc = _encrypt_v1(secret, dep, proj, ak)

    assert enc.startswith("ENC:v1:")
    assert decrypt_aes256_gcm(enc, dep, proj, ak) == secret
    assert decrypt_if_needed(enc, dep, proj, ak) == secret

    # 明文直通与空值兼容
    assert decrypt_if_needed("plain-pass", dep, proj, ak) == "plain-pass"
    assert decrypt_if_needed("", dep, proj, ak) is None
    assert decrypt_if_needed(None, dep, proj, ak) is None

    # 错误密钥必须报错
    with pytest.raises(CryptoError):
        decrypt_aes256_gcm(enc, dep, proj, "wrong-auth-key")

    # 篡改密文/认证标签必须报错
    raw = bytearray(base64.b64decode(enc[len(ENC_PREFIX) :]))
    raw[-1] ^= 0xFF
    tampered = ENC_PREFIX + base64.b64encode(bytes(raw)).decode("ascii")
    with pytest.raises(CryptoError):
        decrypt_aes256_gcm(tampered, dep, proj, ak)

    # 过短密文必须报错
    too_short = ENC_PREFIX + base64.b64encode(b"short").decode("ascii")
    with pytest.raises(CryptoError):
        decrypt_aes256_gcm(too_short, dep, proj, ak)


def test_nacos_registry_decrypts_password_and_hot_reloads(monkeypatch):
    dep, proj, ak = "dep-a", "proj-b", "auth-c"
    enc_pwd = _encrypt_v1("SuperSecretNacosPwd!", dep, proj, ak)

    monkeypatch.setattr(config, "NACOS_PASSWORD", enc_pwd)
    monkeypatch.setattr(config, "DEPLOYMENT_NAME", dep)
    monkeypatch.setattr(config, "DEPLOYMENT_PROJECT_UID", proj)
    monkeypatch.setattr(config, "AUTH_KEY", ak)
    monkeypatch.setattr(config, "NACOS_USERNAME", "nacos")
    monkeypatch.setattr(config, "SERVICE_IP", "10.0.0.12")

    captured_kwargs = {}
    mock_client = MagicMock()
    mock_client.get_config.return_value = (
        "# 注释行\n"
        "weather.url=http://10.20.200.210:8016/weather\n"
        "device.id_map.1=楼顶-1号光伏\n"
        "forecast.ts_alignment=right\n"
    )
    mock_client.add_naming_instance.return_value = True

    def fake_nacos_client(**kwargs):
        captured_kwargs.update(kwargs)
        return mock_client

    fake_mod = types.SimpleNamespace(NacosClient=fake_nacos_client)
    monkeypatch.setitem(sys.modules, "nacos", fake_mod)

    reg = NacosRegistry()
    hot_events = []
    reg.add_listener(lambda cfg: hot_events.append(cfg))

    reg.init()
    reg.register()

    # 校验传入 NacosClient 的是解密后的明文密码
    assert captured_kwargs["password"] == "SuperSecretNacosPwd!"
    assert reg.registered is True
    mock_client.add_naming_instance.assert_called_once_with(
        "norak_solar_forecast",
        "10.0.0.12",
        8008,
        cluster_name="DEFAULT",
        heartbeat_interval=5,
    )

    rcfg = reg.get_remote_config()
    assert rcfg["device.id_map.1"] == "楼顶-1号光伏"
    assert rcfg["forecast.ts_alignment"] == "right"
    # 默认未覆盖项仍存在
    assert rcfg["weather.start_time_key"] == "strat_time"

    # 模拟配置中心热更新
    reg._on_config_change({"content": "forecast.ts_alignment=left\ndevice.id_map.2=停车场南-1号光伏\n"})
    assert len(hot_events) == 1
    assert reg.get_remote_config()["forecast.ts_alignment"] == "left"
    assert reg.get_remote_config()["device.id_map.2"] == "停车场南-1号光伏"

    reg.deregister()
    mock_client.remove_naming_instance.assert_called_once()
