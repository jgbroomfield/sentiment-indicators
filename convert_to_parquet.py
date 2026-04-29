import pandas as pd
import gc

# 1. Enforce strict data types to prevent PyArrow mixed-type errors
# We use float32 to save even more memory during the conversion
strict_dtypes = {
    'Time': str,
    'B Qty': 'float32',
    'B Price': 'float32',
    'A Price': 'float32',
    'A Qty': 'float32',
    'TAS Qty': 'float32',
    'TAS Price': 'float32',
    'Hit/Take': str
}

print("Loading File 1 (This may take a minute)...")
# low_memory=False stops Pandas from trying to guess data types chunk-by-chunk
df1 = pd.read_csv("Merged_MNQ Jun26.csv", dtype=strict_dtypes, low_memory=False)

print("Converting File 1 to Parquet...")
df1.to_parquet("MNQ_Day1.parquet", engine="pyarrow", index=False)
print("✅ File 1 Complete.")

# 2. Delete File 1 from memory to prevent RAM crashes
del df1
gc.collect() 

print("\nLoading File 2 (This may take a minute)...")
df2 = pd.read_csv("Merged_MNQ Jun26 - Copy.csv", dtype=strict_dtypes, low_memory=False)

print("Converting File 2 to Parquet...")
df2.to_parquet("MNQ_Day2.parquet", engine="pyarrow", index=False)
print("✅ File 2 Complete.")

print("\n🎉 All done! You can now use the .parquet files for your Streamlit app.")