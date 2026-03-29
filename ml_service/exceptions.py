class MissingFeaturesError(Exception):
    def __init__(self, feature_names: list[str]) -> None:
        self.feature_names = feature_names
        super().__init__(f'Missing required features: {feature_names}')


class ModelLoadError(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)