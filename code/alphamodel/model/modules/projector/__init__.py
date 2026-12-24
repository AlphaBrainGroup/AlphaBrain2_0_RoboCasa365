"""Context projector: VLM hidden states -> per-block DiT context (`TaskContext.layer_features`)."""

from alphamodel.model.modules.projector.layerwise_projector import LayerwiseProjector, build_layer_map
