from typing import Any, assert_type

import sklearn.metrics
from sklearn.base import BaseEstimator
from sklearn.metrics import *

estimator: BaseEstimator
y_true: list[float]
y_pred: list[float]
# multilabel targets, and the score of each label
Y_true: list[list[float]]
Y_score: list[list[float]]
# two sets of biclusters: the indicators of the rows and of the columns
biclusters_a: tuple[list[list[bool]], list[list[bool]]]
biclusters_b: tuple[list[list[bool]], list[list[bool]]]

###
# A star-import brings the metrics that have been stubbed so far: those for classification,

assert_type(accuracy_score(y_true, y_pred), float)
assert_type(balanced_accuracy_score(y_true, y_pred), float)
assert_type(brier_score_loss(y_true, y_pred), float)
assert_type(class_likelihood_ratios(y_true, y_pred), tuple[float, float])
assert_type(classification_report(y_true, y_pred), str)
assert_type(cohen_kappa_score(y_true, y_pred), float)
assert_type(confusion_matrix(y_true, y_pred).shape, tuple[int, int])
assert_type(d2_brier_score(y_true, y_pred), float)
assert_type(d2_log_loss_score(y_true, y_pred), float)
assert_type(f1_score(y_true, y_pred), float)
assert_type(fbeta_score(y_true, y_pred, beta=0.5), float)
assert_type(hamming_loss(y_true, y_pred), float)
assert_type(hinge_loss(y_true, y_pred), float)
assert_type(jaccard_score(y_true, y_pred), float)
assert_type(log_loss(y_true, y_pred), float)
assert_type(matthews_corrcoef(y_true, y_pred), float)
assert_type(multilabel_confusion_matrix(y_true, y_pred).shape, tuple[int, int, int])
assert_type(precision_recall_fscore_support(y_true, y_pred, average="binary"), tuple[float, float, float, None])
assert_type(precision_score(y_true, y_pred), float)
assert_type(recall_score(y_true, y_pred), float)
assert_type(zero_one_loss(y_true, y_pred), float)

# those for clustering,
assert_type(adjusted_mutual_info_score(y_true, y_pred), float)
assert_type(adjusted_rand_score(y_true, y_pred), float)
assert_type(calinski_harabasz_score(Y_score, y_pred), float)
assert_type(completeness_score(y_true, y_pred), float)
assert_type(consensus_score(biclusters_a, biclusters_b), float)
assert_type(davies_bouldin_score(Y_score, y_pred), float)
assert_type(fowlkes_mallows_score(y_true, y_pred), float)
assert_type(homogeneity_completeness_v_measure(y_true, y_pred), tuple[float, float, float])
assert_type(homogeneity_score(y_true, y_pred), float)
assert_type(mutual_info_score(y_true, y_pred), float)
assert_type(normalized_mutual_info_score(y_true, y_pred), float)
assert_type(pair_confusion_matrix(y_true, y_pred).shape, tuple[int, int])
assert_type(rand_score(y_true, y_pred), float)
assert_type(silhouette_samples(Y_score, y_pred).shape, tuple[int])
assert_type(silhouette_score(Y_score, y_pred), float)
assert_type(v_measure_score(y_true, y_pred), float)

# the distances and the kernels between pairs of samples,
assert_type(euclidean_distances(Y_score).shape, tuple[int, int])
assert_type(nan_euclidean_distances(Y_score).shape, tuple[int, int])
assert_type(pairwise_distances(Y_score).shape, tuple[int, int])
assert_type(pairwise_distances_argmin(Y_score, Y_score).shape, tuple[int])
assert_type(pairwise_distances_argmin_min(Y_score, Y_score)[0].shape, tuple[int])
assert_type(next(pairwise_distances_chunked(Y_score)).shape, tuple[int, int])
assert_type(pairwise_kernels(Y_score).shape, tuple[int, int])

# the metric objects, which compute such distances as well,
assert_type(DistanceMetric.get_metric("haversine").pairwise(Y_score).shape, tuple[int, int])
assert_type(DistanceMetric.get_metric("minkowski", p=3).pairwise(Y_score, Y_score).shape, tuple[int, int])

# those for ranking,
assert_type(auc(y_true, y_pred), float)
assert_type(average_precision_score(y_true, y_pred), float)
assert_type(confusion_matrix_at_thresholds(y_true, y_pred)[0].shape, tuple[int])
assert_type(coverage_error(Y_true, Y_score), float)
assert_type(dcg_score(Y_true, Y_score), float)
assert_type(det_curve(y_true, y_pred)[0].shape, tuple[int])
assert_type(label_ranking_average_precision_score(Y_true, Y_score), float)
assert_type(label_ranking_loss(Y_true, Y_score), float)
assert_type(metric_at_thresholds(y_true, y_pred, accuracy_score)[1].shape, tuple[int])
assert_type(ndcg_score(Y_true, Y_score), float)
assert_type(precision_recall_curve(y_true, y_pred)[0].shape, tuple[int])
assert_type(roc_auc_score(y_true, y_pred), float)
assert_type(roc_curve(y_true, y_pred)[0].shape, tuple[int])
assert_type(top_k_accuracy_score(y_true, y_pred), float)

# those for regression,
assert_type(d2_absolute_error_score(y_true, y_pred), float)
assert_type(d2_pinball_score(y_true, y_pred), float)
assert_type(d2_tweedie_score(y_true, y_pred), float)
assert_type(explained_variance_score(y_true, y_pred), float)
assert_type(max_error(y_true, y_pred), float)
assert_type(mean_absolute_error(y_true, y_pred), float)
assert_type(mean_absolute_percentage_error(y_true, y_pred), float)
assert_type(mean_gamma_deviance(y_true, y_pred), float)
assert_type(mean_pinball_loss(y_true, y_pred), float)
assert_type(mean_poisson_deviance(y_true, y_pred), float)
assert_type(mean_squared_error(y_true, y_pred), float)
assert_type(mean_squared_log_error(y_true, y_pred), float)
assert_type(mean_tweedie_deviance(y_true, y_pred), float)
assert_type(median_absolute_error(y_true, y_pred), float)
assert_type(r2_score(y_true, y_pred), float)
assert_type(root_mean_squared_error(y_true, y_pred), float)
assert_type(root_mean_squared_log_error(y_true, y_pred), float)

# and the scorers, which score the predictions of an estimator with one of these metrics.
assert_type(check_scoring(estimator, "neg_mean_squared_error")(estimator, Y_score, y_true), float)
assert_type(get_scorer("accuracy")(estimator, Y_score, y_true), float)
assert_type(get_scorer_names(), list[str])
assert_type(make_scorer(fbeta_score, beta=0.5)(estimator, Y_score, y_true), float)

# the same functions as attributes of the module
assert_type(sklearn.metrics.accuracy_score(y_true, y_pred), float)
assert_type(sklearn.metrics.f1_score(y_true, y_pred), float)
assert_type(sklearn.metrics.r2_score(y_true, y_pred), float)
assert_type(sklearn.metrics.roc_auc_score(y_true, y_pred), float)
assert_type(sklearn.metrics.mean_squared_error(y_true, y_pred), float)
assert_type(sklearn.metrics.silhouette_score(Y_score, y_pred), float)
assert_type(sklearn.metrics.pairwise_distances(Y_score).shape, tuple[int, int])
assert_type(sklearn.metrics.DistanceMetric.get_metric("euclidean").pairwise(Y_score).shape, tuple[int, int])
assert_type(sklearn.metrics.make_scorer(sklearn.metrics.r2_score)(estimator, Y_score, y_true), float)
assert_type(sklearn.metrics.get_scorer_names(), list[str])

# `sklearn.metrics` imports its submodule for the clustering metrics, which is part of a star-import as well
assert_type(sklearn.metrics.cluster.adjusted_rand_score(y_true, y_pred), float)
assert_type(cluster.adjusted_rand_score(y_true, y_pred), float)
assert_type(cluster.contingency_matrix(y_true, y_pred).shape, tuple[int, int])
# two of its functions are only there
contingency_matrix  # type: ignore[name-defined]  # pyright: ignore[reportUndefinedVariable]  # pyrefly: ignore[unknown-name]
expected_mutual_information  # type: ignore[name-defined]  # pyright: ignore[reportUndefinedVariable]  # pyrefly: ignore[unknown-name]

###
# The metrics that have not been stubbed yet are not included in a star-import.

ConfusionMatrixDisplay  # type: ignore[name-defined]  # pyright: ignore[reportUndefinedVariable]  # pyrefly: ignore[unknown-name]

# they are `Any` if they are used as attributes of the module, and so is every other name that is missing
assert_type(sklearn.metrics.ConfusionMatrixDisplay, Any)
assert_type(sklearn.metrics.does_not_exist, Any)
