# -*- coding: utf-8 -*-
"""企业级敏感配置 AES-256-GCM (ENC:v1) 解密工具。

协议规范：
- 密钥派生：``SHA-256(UTF8(DEPLOYMENT_NAME + DEPLOYMENT_PROJECT_UID + AUTH_KEY))``
  原始 32 字节摘要（三者直接拼接，不加任何分隔符）；
- 加密模式：AES-256-GCM，每次加密使用 12 字节随机 nonce、16 字节认证标签和空 AAD (``b""``)；
- 密文格式：``ENC:v1:`` + 标准 Base64 编码的 ``nonce || ciphertext || tag``。
"""
from __future__ import annotations

import base64
import hashlib
from typing import Optional

ENC_PREFIX = "ENC:v1:"
NONCE_BYTES = 12
TAG_BYTES = 16


class CryptoError(RuntimeError):
    """密文格式非法或 AES-256-GCM 解密校验失败。"""


def derive_aes256_key(
    deployment_name: str,
    deployment_project_uid: str,
    auth_key: str,
) -> bytes:
    """派生 32 字节 AES-256 密钥（无分隔符拼接后取 SHA-256 原始摘要）。"""
    if not (deployment_name or deployment_project_uid or auth_key):
        raise CryptoError(
            "缺少 AES-256-GCM 密钥派生环境变量 "
            "(DEPLOYMENT_NAME / DEPLOYMENT_PROJECT_UID / AUTH_KEY)"
        )
    material = f"{deployment_name}{deployment_project_uid}{auth_key}".encode("utf-8")
    return hashlib.sha256(material).digest()


def is_encrypted_value(value: Optional[str]) -> bool:
    """判断配置值是否为 ``ENC:v1:`` 密文格式。"""
    return bool(value) and value.startswith(ENC_PREFIX)


def decrypt_aes256_gcm(
    encoded_value: str,
    deployment_name: str,
    deployment_project_uid: str,
    auth_key: str,
) -> str:
    """解密 ``ENC:v1:<base64(nonce || ciphertext || tag)>`` 为 UTF-8 明文。"""
    if not encoded_value.startswith(ENC_PREFIX):
        return encoded_value

    b64_payload = encoded_value[len(ENC_PREFIX) :].strip()
    if not b64_payload:
        raise CryptoError("ENC:v1 密文内容为空")

    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except Exception as exc:
        raise CryptoError(f"ENC:v1 Base64 解码失败：{exc}") from exc

    if len(raw) < NONCE_BYTES + TAG_BYTES:
        raise CryptoError(
            f"ENC:v1 密文字节长度非法：{len(raw)}（至少需要 {NONCE_BYTES + TAG_BYTES} 字节）"
        )

    key = derive_aes256_key(deployment_name, deployment_project_uid, auth_key)
    nonce = raw[:NONCE_BYTES]
    ciphertext_and_tag = raw[NONCE_BYTES:]

    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        plaintext_bytes = AESGCM(key).decrypt(nonce, ciphertext_and_tag, b"")
    except Exception as exc:
        raise CryptoError(f"AES-256-GCM 解密或认证标签校验失败：{exc}") from exc

    try:
        return plaintext_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CryptoError(f"解密明文非合法 UTF-8：{exc}") from exc


def decrypt_if_needed(
    value: Optional[str],
    deployment_name: str,
    deployment_project_uid: str,
    auth_key: str,
) -> Optional[str]:
    """若为 ``ENC:v1:`` 密文则解密，否则原样返回（兼容明文或空值）。"""
    if value is None or value == "":
        return None
    if is_encrypted_value(value):
        return decrypt_aes256_gcm(value, deployment_name, deployment_project_uid, auth_key)
    return value
