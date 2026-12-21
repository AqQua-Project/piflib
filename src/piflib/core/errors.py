"""Exceptions raised while converting image sets."""


class TooManySuccessiveFailures(Exception): ...


class ExhaustedLMDBKeyRange(Exception): ...


class NoValidImagesInBundle(Exception): ...
