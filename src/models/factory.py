
_ALIAS = {
    "lstm": "VanillaLSTM",
    "vanillalstm": "VanillaLSTM",
    "transformer": "VanillaTransformer",
    "vanillatransformer": "VanillaTransformer",
    "dlinear": "DLinear",
}

def create_model(modelname: str, params: dict = {}):
    key = _ALIAS.get(modelname.lower(), modelname)
    model_cls = __import__('models').__dict__[key]
    return model_cls(params)
