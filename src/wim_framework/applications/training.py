from wim_framework.corebestand import validate_wim_corebestand


class ApplicationsModelTrainer:
    def __init__(self, model):
        self.model = model

    def train(self, data, *, group_columns=(), **kwargs):
        data = validate_wim_corebestand(data, group_columns)
        if not callable(getattr(self.model, "fit", None)):
            raise NotImplementedError("Dit model implementeert geen fit()")
        return self.model.fit(data, group_columns=group_columns, **kwargs)
