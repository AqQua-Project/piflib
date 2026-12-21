from piflib.core.base import ImageSet


class NullImageSet(ImageSet):
    """An ImageSet that only provides access to metadata."""

    def work_units(self):
        raise NotImplementedError("NullImageSet does not implement work_units()")
