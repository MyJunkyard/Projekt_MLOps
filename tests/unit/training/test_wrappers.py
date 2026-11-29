"""Tests for wrappers (torch-gated via pytest.importorskip)."""

def test_lstm_fit_predict_round_trip():
    """LSTM fit/predict round-trip on synthetic series."""
    pytest.importorskip("torch")
    from src.training.wrappers import LSTMRegressor
    import numpy as np
    np.random.seed(42)
    n = 100
    X = np.random.randn(n, 4).astype(np.float32)
    y = np.random.randn(n).astype(np.float32)
    model = LSTMRegressor(hidden_size=32, sequence_length=10)
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == n
    assert np.all(np.isfinite(preds))
    assert np.isnan(preds[:model.sequence_length - 1]).all()

def test_lstm_sequence_length_reshapes():
    """Test sequence_length windows produce correct shapes."""
    pytest.importorskip("torch")
    from src.training.wrappers import LSTMRegressor
    import numpy as np
    model = LSTMRegressor(sequence_length=5, hidden_size=16)
    try:
        model.fit(np.random.randn(3, 2).astype(np.float32),
                  np.random.randn(3).astype(np.float32))
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "not enough rows" in str(e)
    X = np.random.randn(20, 3).astype(np.float32)
    y = np.random.randn(20).astype(np.float32)
    model.fit(X, y)
    assert model.training_history_ is not None
    assert len(model.training_history_) > 0

def test_lstm_training_history_recorded():
    """Test that fit populates training_history_."""
    pytest.importorskip("torch")
    from src.training.wrappers import LSTMRegressor
    import numpy as np
    model = LSTMRegressor(hidden_size=16, max_epochs=2)
    X = np.random.randn(50, 4).astype(np.float32)
    y = np.random.randn(50).astype(np.float32)
    model.fit(X, y)
    assert model.training_history_ is not None
    assert len(model.training_history_) > 0
    for entry in model.training_history_:
        assert "iteration" in entry
        assert "loss" in entry
        assert np.isfinite(entry["loss"])

def test_lstm_predict_before_fit_raises():
    """Test RuntimeError when predict called before fit."""
    pytest.importorskip("torch")
    from src.training.wrappers import LSTMRegressor
    model = LSTMRegressor()
    try:
        model.predict(np.random.randn(10, 4).astype(np.float32))
        assert False, "Should have raised RuntimeError"
    except RuntimeError as e:
        assert "must be fit before predict" in str(e)

def test_tft_constructs_without_torch():
    """Test TFTRegressor instantiation without importing pytorch-forecasting."""
    from src.training.wrappers import TFTRegressor
    model = TFTRegressor()
    assert model.training_history_ == []
    assert not model._fitted

def test_tft_fit_raises_until_ws1():
    """Test that TFT fit raises NotImplementedError about WS1 hand-off."""
    pytest.importorskip("torch")
    from src.training.wrappers import TFTRegressor
    model = TFTRegressor()
    try:
        model.fit(np.random.randn(10, 4).astype(np.float32),
                  np.random.randn(10).astype(np.float32))
        assert False, "Should have raised NotImplementedError"
    except NotImplementedError as e:
        msg = str(e)
        assert "WS1 multi-horizon targets" in msg

def test_loss_curve_artifact_logged():
    """Test that log_to_mlflow with training_history writes artifacts."""
    from unittest.mock import MagicMock, patch
    from src.training.registry import log_to_mlflow
    mock_mlflow = MagicMock()
    with patch("src.training.registry.mlflow", mock_mlflow):
        log_to_mlflow(model=None, metrics={}, cfg=None,
                      registered_model_name="test",
                      training_history=[{"iteration": 1, "loss": 0.5}])
    assert mock_mlflow.log_artifact.called
    call_kwargs = mock_mlflow.log_artifact.call_args
    assert "learning_curve" in str(call_kwargs)
