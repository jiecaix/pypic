"""Visualization helpers."""

from importlib import import_module

__all__ = [
    "add_cax",
    "arrow",
    "arrowline",
    "create_alpha",
    "deep_blue_white_red",
    "font_params",
    "geometry",
    "get_cmap",
    "get_example",
    "get_transparent_cmap",
    "image",
    "make_axes",
    "make_cbar",
    "make_grid_animation",
    "map_to_rgb",
    "plot_3d_collection",
    "plot_lines",
    "plot_poincare_sphere",
    "set_font",
]

_LAZY_EXPORTS = {
    "add_cax": (".layout", "add_cax"),
    "arrow": (".arrows", "arrow"),
    "arrowline": (".arrows", "arrowline"),
    "create_alpha": (".image", "create_alpha"),
    "deep_blue_white_red": (".image", "deep_blue_white_red"),
    "font_params": (".image", "font_params"),
    "geometry": (".geometry", None),
    "get_cmap": (".image", "get_cmap"),
    "get_example": (".image", "get_example"),
    "get_transparent_cmap": (".image", "get_transparent_cmap"),
    "image": (".image", None),
    "make_axes": (".layout", "make_axes"),
    "make_cbar": (".layout", "make_cbar"),
    "make_grid_animation": (".animation", "make_grid_animation"),
    "map_to_rgb": (".image", "map_to_rgb"),
    "plot_3d_collection": (".collection", "plot_3d_collection"),
    "plot_lines": (".collection", "plot_lines"),
    "plot_poincare_sphere": (".geometry", "plot_poincare_sphere"),
    "set_font": (".image", "set_font"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name, __name__)
        value = module if attr_name is None else getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
