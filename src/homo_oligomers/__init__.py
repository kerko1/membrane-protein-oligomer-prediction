"""homo-oligomers: predicting the oligomeric state of transmembrane homo-oligomers with AlphaFold 3.

The package covers the whole thesis pipeline:

1. :mod:`homo_oligomers.pdbtm`     - extract homo-oligomers from the PDBTM XML dump into FASTA.
2. :mod:`homo_oligomers.fasta`     - FASTA reading/writing and "refilling" chains lost by CD-HIT.
3. :mod:`homo_oligomers.chains`    - validated chain / protein-assembly objects and AF3 chain IDs.
4. :mod:`homo_oligomers.af3_input` - AlphaFold 3 input JSONs (MSA stage and 2-7-mer inference stage).
5. :mod:`homo_oligomers.results`   - collect AF3 ipTM scores, aggregate and evaluate predictions.
6. :mod:`homo_oligomers.tmdet`     - run TMDet on the top-ranked predicted assemblies.

Every step is also exposed on the command line through ``homo-oligomers <subcommand>``
(see :mod:`homo_oligomers.cli`).
"""

__version__ = "1.0.0"

#: Oligomeric states (number of copies of the protomer) that are predicted for every protein.
STATES: tuple[int, ...] = (2, 3, 4, 5, 6, 7)
