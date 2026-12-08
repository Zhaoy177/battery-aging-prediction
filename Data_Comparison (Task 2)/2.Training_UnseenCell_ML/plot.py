import pandas as pd
import matplotlib.pyplot as plt

# Load the JSON file
df_cal = pd.read_json("../Training_Data/json_files/df_files/df_cal_enhanced.json", lines=True)

# Filter for only "K2 Energy LFP18650P" cell type
df_filtered = df_cal[df_cal['Cell_type'] == 'K2 Energy LFP18650P']

# Plot q_dis_rel vs Calendar_DateTime(days)
plt.figure(figsize=(10, 6))
for cell_id in df_filtered['Cell_id'].unique():
   cell_data = df_filtered[df_filtered['Cell_id'] == cell_id]
   plt.plot(cell_data['Calendar_DateTime(days)'], cell_data['q_dis_rel'])

plt.xlabel('Calendar_DateTime(days)')
plt.ylabel('q_dis_rel')
plt.title('Battery Degradation Curves - K2 Energy LFP18650P')
plt.grid(True)
plt.show()