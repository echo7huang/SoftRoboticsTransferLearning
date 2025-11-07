import os
import glob
import re

# Specify the root folder containing TXT files
# Use forward slashes, which work correctly on both Linux and Windows
folder_path = os.path.join('Data', 'New_Data', 'location')
# folder_path = os.path.join('Data', 'Payload', 'Rpi_camera', 'Single_Chamber')


# Get a list of all TXT files in the folder and its subdirectories
txt_files = glob.glob(os.path.join(folder_path, '**', '*.txt'), recursive=True)
print(f"Found {len(txt_files)} text files")

# Process each TXT file found
for full_file_name in txt_files:
    # Read file content
    with open(full_file_name, 'r') as file_id:
        data = file_id.readlines()
    
    # Combine multiple lines into a single string for processing
    data_str = ''.join(data)
    
    # # Replace all ' -> ' with ', ' (already commented in original code)
    # data_str = data_str.replace(' -> ', ', ')
    
    # Write the modified content back to the same file (still in .txt format)
    with open(full_file_name, 'w') as file_id:
        file_id.write(data_str)
    
    # Rename the file from .txt to .csv
    file_path, file_base_name = os.path.split(full_file_name)
    file_base_name = os.path.splitext(file_base_name)[0]
    new_file_name = os.path.join(file_path, f"{file_base_name}.csv")
    os.rename(full_file_name, new_file_name)
    print(f"Processed and renamed {full_file_name} to {new_file_name}")

print("Completed processing and renaming all files.")