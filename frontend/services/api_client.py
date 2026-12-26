"""HTTP REST API client connecting the Streamlit frontend to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import requests
import streamlit as st


DEFAULT_BACKEND_URL = "http://localhost:8000"


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend is unreachable or returns an error status."""


def get_backend_url() -> str:
    """Resolve configurable backend base URL from session, env, or Streamlit secrets."""
    if "backend_url_override" in st.session_state and st.session_state["backend_url_override"]:
        return str(st.session_state["backend_url_override"]).rstrip("/")

    env_url = os.getenv("BACKEND_URL")
    if env_url:
        return env_url.rstrip("/")

    try:
        secret_url = st.secrets.get("BACKEND_URL")
        if secret_url:
            return str(secret_url).rstrip("/")
    except Exception:
        pass

    return DEFAULT_BACKEND_URL


def get_timeout_seconds() -> int:
    try:
        return int(os.getenv("REQUEST_TIMEOUT_SECONDS", "45"))
    except ValueError:
        return 45


@st.cache_data(ttl=30, show_spinner=False)
def _cached_get_health(base_url: str) -> Dict[str, Any]:
    return BigMartAPIClient(base_url=base_url)._request("GET", "/health", timeout=25)


@st.cache_data(ttl=120, show_spinner=False)
def _cached_get_json(base_url: str, path: str) -> Dict[str, Any]:
    return BigMartAPIClient(base_url=base_url)._request("GET", path, timeout=45)


class BigMartAPIClient:
    """Stateless JSON/HTTP client for all FastAPI backend endpoints."""

    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (base_url or get_backend_url()).rstrip("/")
        self.timeout = get_timeout_seconds()

    def _request(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        kwargs.setdefault("timeout", self.timeout)
        try:
            response = requests.request(method=method, url=url, **kwargs)
        except requests.exceptions.ConnectionError as exc:
            raise BackendAPIError(
                f"Cannot connect to FastAPI backend at {self.base_url}. "
                "Verify the backend server is running and BACKEND_URL is configured."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise BackendAPIError(
                f"Request to {url} timed out after {self.timeout}s. "
                "If hosted on a free tier, the backend may be waking up—please retry."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise BackendAPIError(f"Network error calling {url}: {exc}") from exc

        if not response.ok:
            detail = response.text
            try:
                payload = response.json()
                detail = payload.get("detail", detail)
            except ValueError:
                pass
            raise BackendAPIError(f"API error ({response.status_code}): {detail}")

        try:
            return response.json()
        except ValueError as exc:
            raise BackendAPIError(f"Invalid JSON response from {url}") from exc

    def health(self) -> Dict[str, Any]:
        return _cached_get_health(self.base_url)

    def get_dashboard(self) -> Dict[str, Any]:
        return _cached_get_json(self.base_url, "/api/dashboard")

    def get_model_metrics(self) -> Dict[str, Any]:
        return _cached_get_json(self.base_url, "/api/model-metrics")

    def get_feature_importance(self) -> Dict[str, Any]:
        return _cached_get_json(self.base_url, "/api/feature-importance")

    def predict_single(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/api/predict", json=payload)

    def predict_bulk(self, filename: str, file_bytes: bytes) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/predict/bulk",
            files={"file": (filename, file_bytes, "text/csv")},
            timeout=60,
        )

    def get_history(self, limit: int = 100) -> Dict[str, Any]:
        return self._request("GET", "/api/history", params={"limit": limit})

    def clear_history(self) -> Dict[str, Any]:
        return self._request("DELETE", "/api/history")

    def get_dataset_summary(self) -> Dict[str, Any]:
        return _cached_get_json(self.base_url, "/api/dataset/summary")

    def get_dataset_records(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("GET", "/api/dataset/records", params=params)

    def get_sample_bulk_csv(self) -> Dict[str, Any]:
        return self._request("GET", "/api/dataset/sample-bulk-csv")

    def upload_training_dataset(self, filename: str, file_bytes: bytes) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/dataset/upload-and-train",
            files={"file": (filename, file_bytes, "text/csv")},
            timeout=120,
        )
