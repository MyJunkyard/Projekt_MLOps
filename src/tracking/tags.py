"""tracking/tags.py — run and model-version tags the pipeline reads back."""

#: Project stage, logged as the ``stage`` run tag so runs from different
#: stages stay distinguishable. Written by code — never authorable in config.
STAGE = "5"

#: Model-version (and run) tag: whether the version became champion.
PROMOTED_TAG = "promoted"

#: Run tag naming a non-training run's purpose (``kind=promotion`` /
#: ``kind=monitoring``); ``report`` leaves such runs out.
KIND_TAG = "kind"
