from typing import Any


def project_features(
    features: Any,
    *,
    random_state: int = 42,
) -> tuple[Any, Any]:
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or len(features) < 3:
        raise ValueError("features must be a 2D array with at least 3 samples")

    components = min(50, features.shape[0] - 1, features.shape[1])
    pca_features = PCA(
        n_components=components, random_state=random_state
    ).fit_transform(features)
    perplexity = min(30.0, max(2.0, (len(features) - 1) / 3.0))
    tsne_features = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=random_state,
    ).fit_transform(pca_features)
    return pca_features, tsne_features


def plot_projection(
    coordinates: Any,
    labels: Any,
    class_names: tuple[str, ...] = ("Normal", "Benign", "Malignant"),
    *,
    title: str = "Feature projection (visualization only)",
) -> Any:
    import matplotlib.pyplot as plt
    import numpy as np

    coordinates = np.asarray(coordinates)
    labels = np.asarray(labels)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("coordinates must have shape (n_samples, 2)")
    if len(coordinates) != len(labels):
        raise ValueError("coordinates and labels must have the same sample count")

    figure, axis = plt.subplots(figsize=(8, 6))
    for index, name in enumerate(class_names):
        mask = labels == index
        axis.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            label=name,
            alpha=0.75,
        )
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    return figure
