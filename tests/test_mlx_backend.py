
import pytest
import sys
from api.backends.factory import get_backend, reset_backend
try:
    from api.backends.mlx_backend import MlxBackend
    MLX_AVAILABLE = True
except ImportError:
    MlxBackend = None
    MLX_AVAILABLE = False

@pytest.mark.skipif(not MLX_AVAILABLE, reason="MLX backend not available")
class TestMlxBackendSelection:
    
    def teardown_method(self):
        reset_backend()
    
    def test_mlx_backend_via_env(self, monkeypatch):
        monkeypatch.setenv("TTS_BACKEND", "mlx")
        
        backend = get_backend()
        assert isinstance(backend, MlxBackend)
        assert backend.get_backend_name() == "mlx"

    def test_mlx_backend_via_alias(self, monkeypatch):
        monkeypatch.setenv("TTS_BACKEND", "apple_silicon")
        backend = get_backend()
        assert isinstance(backend, MlxBackend)
        
    def test_lx_backend_implements_interface(self, monkeypatch):
        monkeypatch.setenv("TTS_BACKEND", "mlx")
        backend = get_backend()
        assert hasattr(backend, 'initialize')
        assert hasattr(backend, 'generate_speech')
        assert hasattr(backend, 'get_backend_name')
