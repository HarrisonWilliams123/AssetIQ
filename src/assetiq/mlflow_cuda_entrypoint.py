"""MLflow models-from-code entry point for AssetIQ C01."""
import mlflow
from assetiq_cuda_window_scorer import WindowScorer


class ExperimentalAssetIQModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.scorer = WindowScorer(context.artifacts["bundle"])

    def predict(self, context, model_input, params=None):
        return self.scorer.score(model_input)


mlflow.models.set_model(ExperimentalAssetIQModel())
