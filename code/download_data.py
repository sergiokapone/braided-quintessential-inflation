"""Download official DESI DR2 BAO, Pantheon+, and DES-SN5YR Dovekie datasets into data/."""

import os
import urllib.request

URLS = {
    "data/desi_dr2_mean.txt": "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt",
    "data/desi_dr2_cov.txt": "https://raw.githubusercontent.com/CobayaSampler/bao_data/master/desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt",
    "data/pantheon_plus.dat": "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat",
    "data/pantheon_plus_cov.cov": "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov",
    "data/des_y5_hd.csv": "https://raw.githubusercontent.com/des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv",
    "data/des_y5_cov.npz": "https://raw.githubusercontent.com/des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/STAT%2BSYS.npz",
}


def main():
    os.makedirs("data", exist_ok=True)
    for path, url in URLS.items():
        if os.path.exists(path):
            print(f"Already exists: {path}")
            continue
        print(f"Downloading {path} ...")
        urllib.request.urlretrieve(url, path)
        print(f"  Saved ({os.path.getsize(path):,} bytes)")


if __name__ == "__main__":
    main()
