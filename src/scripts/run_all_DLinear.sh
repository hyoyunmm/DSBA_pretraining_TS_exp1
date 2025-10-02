# chmod +x scripts/run_all_DLinear.sh
# bash scripts/run_all_DLinear.sh
for script in scripts/DLinear/*.sh; do
    chmod +x "$script"     # Make the script executable if it's not already
    ./"$script"            # Execute the script
done