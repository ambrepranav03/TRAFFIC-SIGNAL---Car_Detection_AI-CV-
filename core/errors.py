"""Exceptions whose messages are safe to show to ordinary users."""


class AppError(Exception):
    """Base class. str(error) is always a friendly, user-facing message."""


class ImageLoadError(AppError):
    pass


class ModelLoadError(AppError):
    pass


class DetectionError(AppError):
    pass


class VideoLoadError(AppError):
    pass


class LiveStreamError(AppError):
    pass
