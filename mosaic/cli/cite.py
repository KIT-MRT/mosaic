import click

AUTHORS = (
    "Le Large, Nick and Steiner, Marlon and Wang, Lingguang and Poh, Willi and "
    'Pauls, Jan-Hendrik and Ta\\c{s}, {\\"{O}}mer {\\c{S}}ahin and Stiller, Christoph'
)
TITLE = "Mosaic: An Extensible Framework for Composing Rule-Based and Learned Motion Planners"

IROS_CITATION = f"""\
@inproceedings{{lelarge2026mosaic,
  title={{{TITLE}}},
  author={{{AUTHORS}}},
  booktitle={{Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)}},
  pages={{5991--5998}},
  year={{2026}},
  address={{Pittsburgh, PA, USA}},
  doi={{10.1109/IROS61738.2026.11776088}},
}}"""

ARXIV_CITATION = f"""\
@misc{{lelarge2026mosaic,
  title={{{TITLE}}},
  author={{{AUTHORS}}},
  year={{2026}},
  eprint={{2604.13853}},
  archivePrefix={{arXiv}},
  primaryClass={{cs.RO}},
  url={{https://arxiv.org/abs/2604.13853}},
}}"""


@click.command()
@click.option(
    "--arxiv", is_flag=True, help="Cite the arXiv preprint instead of the IROS paper."
)
def cite(arxiv: bool) -> None:
    """Print the BibTeX citation for Mosaic."""
    click.echo(ARXIV_CITATION if arxiv else IROS_CITATION)
