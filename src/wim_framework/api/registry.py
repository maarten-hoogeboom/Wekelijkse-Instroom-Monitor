"""Registraties voor modelklassen en losse functies.

    register_model/register_function zijn equivalenten voor modelregistraties.
    De application/conversion-pipeline accepteert een modelklasse met forecast()
    of een functie (data, *, group_columns, **config).
    """


class Registry:
    def __init__(self, kind):
        self.kind = kind
        self._entries = {}

    def register(self, name, implementation, *, replace=False):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Registratienaam mag niet leeg zijn")
        if not callable(implementation):
            raise TypeError("Registreer een klasse of callable functie")
        if name in self._entries and not replace:
            raise ValueError(f"{self.kind} '{name}' is al geregistreerd; gebruik replace=True")
        self._entries[name] = implementation

    def get(self, name):
        try:
            return self._entries[name]
        except KeyError as exc:
            raise ValueError(f"{self.kind} '{name}' niet gevonden; beschikbaar: {self.list()}") from exc

    def list(self):
        return list(self._entries)

    def __contains__(self, name):
        return name in self._entries

    register_loader = register
    register_model = register
    register_function = register
    get_loader = get
    get_model = get
    get_function = get
    list_loaders = list
    list_models = list
    list_functions = list


class LoaderRegistry(Registry):
    def __init__(self):
        super().__init__("Loader")


class ApplicationsModelRegistry(Registry):
    def __init__(self):
        super().__init__("Applications model/function")


class ConversionsModelRegistry(Registry):
    def __init__(self):
        super().__init__("Conversions model/function")


loader_registry = LoaderRegistry()
applications_registry = ApplicationsModelRegistry()
conversions_registry = ConversionsModelRegistry()
predictions_registry = Registry("Prediction function")
posterior_registry = Registry("Posterior function")


def _register_defaults():
    from wim_framework.data.loaders import StudielinkLoader, WeeklyCountsLoader
    from wim_framework.applications.model import SimpleApplicationsModel
    from wim_framework.conversions.model import BetaBinomialConversions
    from wim_framework.predictions.combiner import combine_independent_moments
    from wim_framework.posterior.normal_normal import combine_normal_normal

    loader_registry.register_loader("studielink", StudielinkLoader)
    loader_registry.register_loader("weekly_counts", WeeklyCountsLoader)
    applications_registry.register_model("simple_counts", SimpleApplicationsModel)
    conversions_registry.register_model("beta_binomial", BetaBinomialConversions)
    predictions_registry.register_function("independent_moments", combine_independent_moments)
    posterior_registry.register_function("normal_normal", combine_normal_normal)


_register_defaults()
