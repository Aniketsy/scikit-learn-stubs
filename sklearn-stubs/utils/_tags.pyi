from dataclasses import dataclass
from typing import Protocol, type_check_only

@type_check_only
class _HasTags(Protocol):
    def __sklearn_tags__(self, /) -> Tags: ...

###

@dataclass(slots=True)
class InputTags:
    one_d_array: bool = False
    two_d_array: bool = True
    three_d_array: bool = False
    sparse: bool = False
    categorical: bool = False
    string: bool = False
    dict: bool = False
    positive_only: bool = False
    allow_nan: bool = False
    pairwise: bool = False

@dataclass(slots=True)
class TargetTags:
    required: bool
    one_d_labels: bool = False
    two_d_labels: bool = False
    positive_only: bool = False
    multi_output: bool = False
    single_output: bool = True

@dataclass(slots=True)
class TransformerTags:
    preserves_dtype: list[str] = ...

@dataclass(slots=True)
class ClassifierTags:
    poor_score: bool = False
    multi_class: bool = True
    multi_label: bool = False

@dataclass(slots=True)
class RegressorTags:
    poor_score: bool = False

@dataclass(slots=True)
class Tags:
    estimator_type: str | None
    target_tags: TargetTags
    # NOTE: The next three are annotated like in scikit-learn itself: each is `None`, unless the estimator is of that type.
    # The mixins of `sklearn.base` set the ones that apply (e.g. `ClassifierMixin` sets `classifier_tags`), but that is not
    # visible in the type of `Tags`, so they have to be narrowed before their fields are accessed.
    transformer_tags: TransformerTags | None = None
    classifier_tags: ClassifierTags | None = None
    regressor_tags: RegressorTags | None = None
    array_api_support: bool = False
    no_validation: bool = False
    non_deterministic: bool = False
    requires_fit: bool = True
    _skip_test: bool = False
    input_tags: InputTags = ...

def get_tags(estimator: _HasTags) -> Tags: ...
