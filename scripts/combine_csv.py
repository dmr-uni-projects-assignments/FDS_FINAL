import glob
import os
import sys
import pandas as pd

input_folder = sys.argv[1]
output_file = sys.argv[2]

csv_files = sorted(glob.glob(os.path.join(input_folder, "*.csv")))
dfs = [pd.read_csv(f) for f in csv_files]
combined_df = pd.concat(dfs, ignore_index=True)

combined_df.to_csv(output_file, index=False)