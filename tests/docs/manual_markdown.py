"""Read the Markdown fences that supply the manual's examples and commands."""

from markdown import Markdown
from pymdownx.superfences import SuperFencesCodeExtension, highlight_validator


def page_blocks(source):
    """Collect fence bodies in page order and keep the lines outside them."""
    blocks = []

    def collect(body, language, *args, **kwargs):
        blocks.append((language, body))
        return "<pre></pre>"

    fence = {"name": "*", "class": "", "format": collect, "validator": highlight_validator}
    parser = Markdown(extensions=["attr_list", SuperFencesCodeExtension(custom_fences=[fence])])
    outside = parser.preprocessors["fenced_code_block"].run(source.splitlines())
    return outside, blocks
