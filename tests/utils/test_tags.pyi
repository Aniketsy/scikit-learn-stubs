from typing import assert_type

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import ClassifierTags, InputTags, RegressorTags, Tags, TargetTags, TransformerTags, get_tags

class _Classifier(ClassifierMixin, BaseEstimator): ...

# an estimator that doesn't inherit from `BaseEstimator`
class _DuckTyped:
    def __sklearn_tags__(self) -> Tags: ...

classifier: _Classifier
duck_typed: _DuckTyped
# the tags of an arbitrary estimator
other_tags: Tags

###
# get_tags

tags = get_tags(classifier)
assert_type(tags, Tags)
assert_type(get_tags(duck_typed), Tags)
assert_type(get_tags(estimator=classifier), Tags)

get_tags()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# this requires an estimator instance, and raises otherwise
get_tags(_Classifier)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
get_tags(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Tags

assert_type(tags.estimator_type, str | None)
assert_type(tags.target_tags, TargetTags)
assert_type(tags.transformer_tags, TransformerTags | None)
assert_type(tags.classifier_tags, ClassifierTags | None)
assert_type(tags.regressor_tags, RegressorTags | None)
assert_type(tags.array_api_support, bool)
assert_type(tags.no_validation, bool)
assert_type(tags.non_deterministic, bool)
assert_type(tags.requires_fit, bool)
assert_type(tags._skip_test, bool)
assert_type(tags.input_tags, InputTags)

assert_type(Tags(estimator_type=None, target_tags=TargetTags(required=False)), Tags)
assert_type(Tags("classifier", TargetTags(required=True), classifier_tags=ClassifierTags(multi_label=True)), Tags)
assert_type(Tags(None, TargetTags(False), None, None, None, False, False, False, True, False, InputTags()), Tags)

Tags()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
Tags(estimator_type=None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
Tags(estimator_type=1, target_tags=TargetTags(required=False))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Tags(estimator_type=None, target_tags=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the tags are meant to be modified in `__sklearn_tags__`
tags.estimator_type = "classifier"
tags.estimator_type = None
tags.classifier_tags = ClassifierTags()
tags.target_tags.required = True
tags.input_tags.sparse = True
tags.input_tags.sparse = "yes"  # type: ignore[assignment]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[bad-assignment]
tags.requires_fitting = False  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]

# the tags of an estimator type are `None` unless the estimator is of that type, so they have to be narrowed before use
other_tags.classifier_tags.multi_class = False  # type: ignore[union-attr]  # pyright: ignore[reportOptionalMemberAccess]  # pyrefly: ignore[missing-attribute]
if other_tags.classifier_tags is not None:
    other_tags.classifier_tags.multi_class = False
if other_tags.regressor_tags is not None:
    assert_type(other_tags.regressor_tags.poor_score, bool)
if other_tags.transformer_tags is not None:
    assert_type(other_tags.transformer_tags.preserves_dtype, list[str])

###
# InputTags

input_tags = InputTags()
assert_type(input_tags, InputTags)
assert_type(InputTags(sparse=True, allow_nan=True), InputTags)
assert_type(InputTags(False, True, False, False, False, False, False, False, False, False), InputTags)
assert_type(input_tags.one_d_array, bool)
assert_type(input_tags.two_d_array, bool)
assert_type(input_tags.three_d_array, bool)
assert_type(input_tags.sparse, bool)
assert_type(input_tags.categorical, bool)
assert_type(input_tags.string, bool)
assert_type(input_tags.dict, bool)
assert_type(input_tags.positive_only, bool)
assert_type(input_tags.allow_nan, bool)
assert_type(input_tags.pairwise, bool)

InputTags(sparse_output=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# TargetTags

target_tags = TargetTags(required=True)
assert_type(target_tags, TargetTags)
assert_type(TargetTags(True, one_d_labels=True, multi_output=True), TargetTags)
assert_type(target_tags.required, bool)
assert_type(target_tags.one_d_labels, bool)
assert_type(target_tags.two_d_labels, bool)
assert_type(target_tags.positive_only, bool)
assert_type(target_tags.multi_output, bool)
assert_type(target_tags.single_output, bool)

TargetTags()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# TransformerTags, ClassifierTags, and RegressorTags

assert_type(TransformerTags(), TransformerTags)
assert_type(TransformerTags(preserves_dtype=["float64", "float32"]), TransformerTags)
assert_type(TransformerTags().preserves_dtype, list[str])

assert_type(ClassifierTags(), ClassifierTags)
assert_type(ClassifierTags(poor_score=True, multi_class=False, multi_label=True), ClassifierTags)
assert_type(ClassifierTags().poor_score, bool)
assert_type(ClassifierTags().multi_class, bool)
assert_type(ClassifierTags().multi_label, bool)

assert_type(RegressorTags(), RegressorTags)
assert_type(RegressorTags(poor_score=True).poor_score, bool)

TransformerTags(preserves_dtype="float64")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RegressorTags(multi_label=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
