# chmod +x src/scripts/run_all_VanillaTransformer.sh
# bash src/scripts/run_all_VanillaTransformer.sh
for script in src/scripts/VanillaTransformer/*.sh; do
    chmod +x "$script"     # Make the script executable if it's not already
    ./"$script"            # Execute the script
done