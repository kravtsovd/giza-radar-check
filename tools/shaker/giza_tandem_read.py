"""Orbit-only consistency check for the two Copernicus source footprints over Giza.
The historical elements are estimates. No baseline is derived by differencing two routine TLEs.
https://source.coop/portolan-mirrors/copernicus-dem/source-acquisitions
https://huggingface.co/datasets/oxzoid/space-track-tle-history
"""
import argparse
from pathlib import Path
import orbit_read as ar

SIZES={2011:277813406,2012:262653440}
SCENES={'1043518_12':'2011-10-22T15:54:00','1083071_14':'2012-09-05T15:55:00'}
NAMES={31698:'TerraSAR-X',36605:'TanDEM-X'}


def collect(out,inspect):
    # don't mix these element groups with the earlier COSMO-SkyMed survey.
    ar.SIZES=SIZES
    ar.CATS=list(NAMES)
    ar.GIZA=[[k,t[:10]] for k,t in SCENES.items()]
    for year in SIZES:
        ar.main(year,out/'tdx_elements',inspect,None)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',required=True,type=Path)
    parser.add_argument('--inspect',action='store_true')
    a=parser.parse_args()
    collect(a.folder,a.inspect)

