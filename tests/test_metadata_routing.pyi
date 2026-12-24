from typing import Literal, NoReturn, Self, assert_type, override

from sklearn.base import BaseEstimator
from sklearn.utils import Bunch, metadata_routing
from sklearn.utils._metadata_requests import (
    COMPOSITE_METHODS,
    METHODS,
    SIMPLE_METHODS,
    VALID_REQUEST_VALUES,
    MethodPair,
    RequestMethod,
    RouterMappingPair,
    _auto_requests_enabled,
    request_is_alias,
    request_is_valid,
)
from sklearn.utils.metadata_routing import (
    CALLBACK_METHODS,
    CALLBACK_NOT_ROUTED_PARAMS,
    UNCHANGED,
    UNUSED,
    WARN,
    AutoRequestMixin,
    MetadataRequest,
    MetadataRouter,
    MethodMapping,
    MethodMetadataRequest,
    _MetadataRequester,
    _RoutingNotSupportedMixin,
    _manual_routing,
    _raise_for_params,
    _raise_for_unsupported_routing,
    _routing_enabled,
    get_routing_for_object,
    process_routing,
)

class _Router(BaseEstimator):
    @override
    def get_metadata_routing(self) -> MetadataRouter: ...

class _Unsupported(_RoutingNotSupportedMixin, BaseEstimator): ...

# the `set_{method}_request` methods only exist at runtime for the methods that accept metadata
class _AutoRequester(AutoRequestMixin, _MetadataRequester):
    def fit(self, X: object, y: object, sample_weight: object = None) -> Self: ...
    def split(self, X: object, y: object = None, groups: object = None) -> list[int]: ...

estimator: BaseEstimator
router_estimator: _Router
unsupported: _Unsupported
auto_requester: _AutoRequester

###
# the constants

assert_type(SIMPLE_METHODS, list[str])
assert_type(COMPOSITE_METHODS, dict[str, list[str]])
assert_type(METHODS, list[str])
assert_type(CALLBACK_METHODS, list[str])
assert_type(CALLBACK_NOT_ROUTED_PARAMS, set[str])
assert_type(VALID_REQUEST_VALUES, list[bool | str | None])
assert_type(UNUSED, Literal["$UNUSED$"])
assert_type(WARN, Literal["$WARN$"])
assert_type(UNCHANGED, Literal["$UNCHANGED$"])
assert_type(metadata_routing.UNCHANGED, Literal["$UNCHANGED$"])

# other libraries add their own methods
assert_type(SIMPLE_METHODS.append("fit_resample"), None)
assert_type(METHODS.append("fit_resample"), None)

###
# the helper functions

assert_type(_routing_enabled(), bool)
assert_type(_auto_requests_enabled(), bool)
assert_type(request_is_alias("sample_weight"), bool)
assert_type(request_is_valid(None), bool)
assert_type(_raise_for_params({"sample_weight": None}, estimator, "fit"), None)
assert_type(_raise_for_params({}, estimator, None, allow=["sample_weight"]), None)
assert_type(_raise_for_unsupported_routing(estimator, "fit", sample_weight=None), None)
assert_type(_manual_routing({"estimator": {"fit": {"sample_weight": None}}, "splitter": None}), Bunch)

_raise_for_params(["sample_weight"], estimator, "fit")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# MethodMetadataRequest

method_request = MethodMetadataRequest(estimator, "fit")
assert_type(method_request, MethodMetadataRequest)
assert_type(MethodMetadataRequest(owner="function", method="fit", requests={"sample_weight": True}), MethodMetadataRequest)
assert_type(method_request.owner, object)
assert_type(method_request.method, str)
assert_type(method_request.requests, dict[str, bool | str | None])
assert_type(method_request.add_request(param="sample_weight", alias=True), MethodMetadataRequest)
assert_type(method_request.add_request(param="sample_weight", alias="weights"), MethodMetadataRequest)
assert_type(method_request.add_request(param="sample_weight", alias=None), MethodMetadataRequest)
assert_type(method_request.add_request(param="sample_weight", alias=UNUSED), MethodMetadataRequest)
assert_type(method_request.add_auto_request("sample_weight", "groups"), MethodMetadataRequest)
assert_type(method_request.__sklearn_clone__(), MethodMetadataRequest)
assert_type(method_request._consumes(["sample_weight"]), set[str])
assert_type(method_request._serialize(), dict[str, bool | str | None])

method_request.add_request("sample_weight", True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
method_request.add_request(param="sample_weight", alias=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# MetadataRequest

request = MetadataRequest(owner=estimator)
assert_type(request, MetadataRequest)
assert_type(request.owner, object)
assert_type(request.fit, MethodMetadataRequest)
assert_type(request.score, MethodMetadataRequest)
assert_type(request.on_fit_task_begin, MethodMetadataRequest)
assert_type(request.fit_transform, MethodMetadataRequest)
assert_type(request.fit_predict, MethodMetadataRequest)
assert_type(request.fit.add_request(param="sample_weight", alias=True).requests, dict[str, bool | str | None])
assert_type(request.consumes("fit", ["sample_weight"]), set[str])
assert_type(request.consumes(method="fit", params={"sample_weight": None}.keys()), set[str])
assert_type(request.__sklearn_clone__(), MetadataRequest)
assert_type(request._serialize(), dict[str, dict[str, bool | str | None]])

MetadataRequest()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# only the methods of scikit-learn itself are known
request.fit_resample  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# MethodMapping

mapping = MethodMapping()
assert_type(mapping, MethodMapping)
assert_type(mapping.add(caller="fit", callee="fit"), MethodMapping)
assert_type(mapping.add(caller="fit", callee="fit").add(caller="predict", callee="predict"), MethodMapping)
assert_type(mapping._serialize(), list[dict[str, str]])
for method_pair in mapping:
    assert_type(method_pair, MethodPair)
    assert_type(method_pair.caller, str)
    assert_type(method_pair.callee, str)

mapping.add("fit", "fit")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
mapping.add(caller="fit")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# MetadataRouter

router = MetadataRouter(owner=estimator)
assert_type(router, MetadataRouter)
assert_type(router.owner, object)
assert_type(router.add(method_mapping=mapping, estimator=estimator), MetadataRouter)
assert_type(router.add(estimator=estimator, splitter=None, method_mapping=mapping), MetadataRouter)
assert_type(router.add_self_request(estimator), MetadataRouter)
assert_type(router.add_self_request(request), MetadataRouter)
assert_type(router.add_self_request(estimator).add(method_mapping=mapping, estimator=estimator), MetadataRouter)
assert_type(router.consumes("fit", ["sample_weight"]), set[str])
assert_type(router.consumes(method="fit", params={"sample_weight": None}.keys()), set[str])
assert_type(router.route_params(caller="fit", params={"sample_weight": None}), Bunch)
assert_type(router.validate_metadata(method="fit", params={"sample_weight": None}), None)
assert_type(router.__sklearn_clone__(), MetadataRouter)
for name, router_pair in router:
    assert_type(name, str)
    assert_type(router_pair, RouterMappingPair)
    assert_type(router_pair.mapping, MethodMapping)
    assert_type(router_pair.router, MetadataRequest | MetadataRouter)
    if isinstance(router_pair.router, MetadataRequest):
        assert_type(router_pair.router.fit, MethodMetadataRequest)

router.add(estimator=estimator)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
router.add(method_mapping="one-to-one", estimator=estimator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
router.add_self_request("estimator")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
router.route_params("fit", {})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]

###
# get_routing_for_object

assert_type(get_routing_for_object(), MetadataRequest)
assert_type(get_routing_for_object(None), MetadataRequest)
assert_type(get_routing_for_object(request), MetadataRequest)
assert_type(get_routing_for_object(router), MetadataRouter)
assert_type(get_routing_for_object(estimator), MetadataRequest | MetadataRouter)
assert_type(get_routing_for_object(router_estimator), MetadataRouter)
assert_type(get_routing_for_object("no routing"), MetadataRequest | MetadataRouter)

###
# _MetadataRequester

assert_type(estimator.get_metadata_routing(), MetadataRequest | MetadataRouter)
assert_type(router_estimator.get_metadata_routing(), MetadataRouter)
assert_type(estimator._get_metadata_request(), MetadataRequest)
assert_type(estimator._get_class_level_metadata_request_values("fit"), dict[str, bool | str | None])
assert_type(BaseEstimator._get_class_level_metadata_request_values("fit", ignore_params=["X"]), dict[str, bool | str | None])
assert_type(auto_requester.set_fit_request(sample_weight=True), _AutoRequester)
assert_type(auto_requester.set_split_request(groups="groups"), _AutoRequester)
assert_type(auto_requester._auto_request_sample_weight, bool)

# an estimator returns either its requests or a router, so the result cannot be used as one of the two without narrowing it
estimator.get_metadata_routing().fit  # type: ignore[union-attr]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
# the requests of the estimator itself
assert_type(estimator._get_metadata_request().fit.add_auto_request("X_val", "y_val"), MethodMetadataRequest)

# RequestMethod
assert_type(RequestMethod("fit", ["sample_weight"]).__get__(estimator, BaseEstimator)(sample_weight=True), BaseEstimator)
assert_type(RequestMethod("fit", ["sample_weight"]).keys, list[str])

###
# process_routing

assert_type(process_routing(estimator, "fit"), Bunch)
assert_type(process_routing(estimator, "fit", sample_weight=None, groups=[0, 1]), Bunch)
assert_type(process_routing(router, "score", sample_weight=None), Bunch)

process_routing(estimator)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
process_routing(estimator, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# _RoutingNotSupportedMixin

# NOTE: This has to be the last test, because everything that comes after a call that never returns is unreachable, and
# therefore not checked.
assert_type(unsupported.get_metadata_routing(), NoReturn)
