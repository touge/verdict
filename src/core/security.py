"""API 安全认证模块（对齐 IndexTTS-API 与 KamlPro Bearer Token 鉴权契约）。

- 令牌来源：优先读取环境变量 ``VERDICT_API_TOKEN``，否则读取 ``config.yaml`` 的 ``api.token``。
- 若两者均为空，则跳过鉴权（仅限本机/内网开发调试）；公网部署务必配置强随机令牌。
- 业务/调度接口仅接受 ``Authorization: Bearer <token>`` 请求头。
- 媒体试听与下载接口（``/preview/...``、``/files/...``）额外允许 ``?token=<token>`` 查询参数，
  以便浏览器 ``<audio>`` 标签直接播放。
- 使用 ``hmac.compare_digest`` 进行常量时间比对，且不在日志中打印提交的令牌内容。
"""

import hmac
import logging
from typing import Optional

from fastapi import Depends, HTTPException, Query, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.core.runtime import API_TOKEN

logger = logging.getLogger(__name__)

# auto_error=False 确保 api.token 留空（开发模式）时无需伪造请求头也能放行
_bearer_scheme = HTTPBearer(auto_error=False)


def _token_matches(provided: str, expected: str) -> bool:
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _raise_missing() -> None:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Not authenticated",
    )


def _raise_invalid() -> None:
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid authentication token",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _client_label(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def verify_token(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> Optional[str]:
    """校验 ``Authorization: Bearer <token>`` 请求头（用于业务与调度接口）。"""
    if not API_TOKEN:
        return None
    if credentials is None or not credentials.credentials:
        logger.warning("Missing Bearer token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
        _raise_missing()
    if credentials.scheme.lower() != "bearer" or not _token_matches(credentials.credentials, API_TOKEN):
        logger.warning("Invalid Bearer token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
        _raise_invalid()
    return credentials.credentials


def verify_media_token(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    token: Optional[str] = Query(default=None, description="可选查询参数令牌（供浏览器 <audio> 直连试听/下载）"),
) -> Optional[str]:
    """校验 ``Authorization: Bearer <token>`` 或 ``?token=<token>``（用于试听与下载接口）。"""
    if not API_TOKEN:
        return None
    if credentials is not None and credentials.credentials:
        if credentials.scheme.lower() != "bearer" or not _token_matches(credentials.credentials, API_TOKEN):
            logger.warning("Invalid media Bearer token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
            _raise_invalid()
        return credentials.credentials
    if token:
        if not _token_matches(token, API_TOKEN):
            logger.warning("Invalid media query token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
            _raise_invalid()
        return token
    logger.warning("Missing media token: %s %s (from %s)", request.method, request.url.path, _client_label(request))
    _raise_missing()
