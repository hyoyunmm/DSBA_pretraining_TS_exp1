# chmod +x src/scripts/run_all_VanillaLSTM.sh
# bash src/scripts/run_all_VanillaLSTM.sh
for script in src/scripts/VanillaLSTM/*.sh; do
    chmod +x "$script"     # Make the script executable if it's not already
    ./"$script"            # Execute the script
done