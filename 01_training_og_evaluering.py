# ==================================================
# Cable type reconstruction - training and validation
# ==================================================
# This script trains the transition model on Y, reconstructs X,
# evaluates the predictions, and visualises the validation results.

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    log_loss,
)

t_s = 0.25 #test_size
r_s = 50 # random_state

# Step 1: Load files
# 1.1: Indlæs alle topologier og deres tilhørende kabeldata.
# 1.2: Identificér kendte og ukendte kabeltyper.
# 1.3: Indlæs databladsværdier for kabeltypernes impedanser.

# --------------------------------------------------
# Step 1: Load files
# --------------------------------------------------

base_path = Path("100topologier")

grid_folders = sorted(
    folder for folder in base_path.iterdir()
    if folder.is_dir() and
    (folder / "segments.csv").exists() and
    (folder / "edges.csv").exists() and
    (folder / "nodes.csv").exists()
)

print(f"Found {len(grid_folders)} complete topologies")


# --------------------------------------------------
# Step 1.1: Load all data
# --------------------------------------------------

all_segments = []
all_edges = []
all_nodes = []

for folder in grid_folders:

    # Load CSV files
    edges = pd.read_csv(folder / "edges.csv")
    segments = pd.read_csv(folder / "segments.csv")
    nodes = pd.read_csv(folder / "nodes.csv")

    # Add topology ID
    grid_id = folder.name.replace("grid_", "")

    segments["grid_id"] = grid_id
    edges["grid_id"] = grid_id
    nodes["grid_id"] = grid_id

    # Store data
    all_segments.append(segments)
    all_edges.append(edges)
    all_nodes.append(nodes)


# --------------------------------------------------
# Step 1.2: Combine all topologies
# --------------------------------------------------

all_segments = pd.concat(all_segments, ignore_index=True)
all_edges = pd.concat(all_edges, ignore_index=True)
all_nodes = pd.concat(all_nodes, ignore_index=True)


# --------------------------------------------------
# Step 1.3: Separate known and unknown cable types
# --------------------------------------------------

#Vi ved at alle de kendte segmenter ikke er dem der har asset i sin type_description_raw, og ej heller unknown i sin description_status 
known_segments = all_segments[
    (all_segments["type_description_raw"] != "Asset") &
    (all_segments["description_status"] != "unknown")
].copy()


#ligesom før ved vi at alle de ukendte segmenter er dem der har asset i sin type_description_raw, eller unknown i sin description_status
unknown_segments = all_segments[
    (all_segments["type_description_raw"] == "Asset") |
    (all_segments["description_status"] == "unknown") |
    (all_segments["type_description_raw"].isna())
].copy()


# --------------------------------------------------
# Step 1.4: Check data
# --------------------------------------------------

print(f"\nTotal segments: {len(all_segments)}")
print(f"Known segments: {len(known_segments)}")
print(f"Unknown segments: {len(unknown_segments)}")

print("\nCable type distribution:")
print(known_segments["type_description_raw"].value_counts())

#3X50 PSP AL/SM + 35 CU, r= , x= , z=
#3X95 PSP AL/SM + 35 CU, r= , x= , z=
#4X10 PVIKS CU, r= 0.00183000, x=0.00009700, z=0.00183257
#4X150 PEX AL/SE, r= 0.00020600, x=0.00006800, z=0.00021693
#4X150 PEX M AL, r= , x= , z=
#4X150 PVC AL/SE, r= , x= , z=
#4X150 PVIKS AL, r= , x= , z=
#4X16 NOAK CU, r=0.000068 , x= , z=
#4X240 PEX AL/SE, r= , x= , z=
#4X25 NOIK CU,  r= , x= , z=
#4X50 PEX AL/SE, r= 0.00064100, x=0.00007200, z=0.00064503
#4X50 PVC AL/SE, r= , x= , z=
#4X70 APB CU, r= , x= , z=
#4X70 PVIKS CU, r= , x= , z=
#4X95 PEX AL/SE, r= 0.00032000, x=0.00007000, z=0.00032757
#4X95 PEX M AL, r= , x= , z=
#4X95 PEX-AL-S/SM, r= , x= , z=
#4X95 PVC-M-AL/SE, r= , x= , z=
#4X95 PVIKS AL, r= , x= , z=

#Collecting r, x, z values for each cable type from the known segments
valid = known_segments[
    (known_segments["length_m"] > 0) &
    (known_segments["r_raw"] > 0) &
    (known_segments["x_raw"] > 0)
].copy()

# Per-metre values for every segment
valid["r_constant"] = valid["r_raw"] / valid["length_m"]
valid["x_constant"] = valid["x_raw"] / valid["length_m"]
valid["z_constant"] = valid["r_constant"]+1j*valid["x_constant"]

# One row per cable type: mean value, spread, and how many segments it is based on
cable_constants = (
    valid.groupby("type_description_raw")
    .agg(
        r_constant=("r_constant", "mean"),
        x_constant=("x_constant", "mean"),
        z_constant=("z_constant", "mean"),
        n_segments=("r_constant", "size"),
    )
)

pd.set_option("display.float_format", lambda v: f"{v:.8f}")
print(cable_constants)



#step 2: Opdel data i trænings- og testdata
# 2.1: Udvælg en tilfældigt del af de kendte kabeltyper.
# 2.2: Gem de udvalgte kabeltyper som X (testdata).
# 2.3: Gem den restende del som Y (træningsdata).

#2.1: Udvælg en tilfældigt del af de kendte kabeltyper.

# --------------------------------------------------
# Step 2: Split data
# --------------------------------------------------

# 2.1: Split known segments into training and test data

Y, X = train_test_split(
    known_segments,
    test_size=t_s,
    random_state=r_s,
    shuffle=True
)

# 2.2: Reset index
X = X.reset_index(drop=True)
Y = Y.reset_index(drop=True)


# --------------------------------------------------
# Step 2.3: Check split
# --------------------------------------------------

print(f"\nTraining data: {len(Y)} segments")
print(f"Test data: {len(X)} segments")

print(f"\nTraining percentage: {len(Y)/len(known_segments)*100:.1f}%")
print(f"Test percentage: {len(X)/len(known_segments)*100:.1f}%")

print("\nTraining cable type distribution:")
print(Y["type_description_raw"].value_counts())


# Step 3: Estimate the probability model
# 3.1: Brug Y til at estimere sandsynlighederne for kabeltyperne
# 3.2: enten via bayes, MLE eller markov model.
# 3.2.1: Bayes: P(nuværende kabel type | tidligere kabel type)
# 3.2.2: MLE: P(nuværende kabel type | tidligere kabel type) = antal gange nuværende kabeltype forekommer efter tidligere kabeltype / antal gange tidligere kabeltype forekommer



# --------------------------------------------------
# Step 3.1: Identify consecutive cable types
# --------------------------------------------------

# A segment is identified by its topology, edge and position.
# This allows us to match segments in Y to their position
# in the original network.

segment_key = ["grid_id", "edge_id", "position"]

# Check that the segment identifiers are unique
if all_segments.duplicated(segment_key).any():
    raise ValueError("Segment identifiers are not unique.")

# Store the known cable types from Y
training_types = {
    (row.grid_id, row.edge_id, row.position): row.type_description_raw
    for row in Y.itertuples()
}

# Store the ordered segments belonging to each edge
edge_sequences = {}

# Store all directed edges, oriented away from the root
directed_edges = []

for grid_id in all_edges["grid_id"].unique():

    edges = all_edges[all_edges["grid_id"] == grid_id].copy()
    nodes = all_nodes[all_nodes["grid_id"] == grid_id].copy()
    segments = all_segments[all_segments["grid_id"] == grid_id].copy()

    # Find root node
    root_nodes = nodes[nodes["is_root"] == True]["node_id"].tolist()

    if len(root_nodes) != 1:
        raise ValueError(
            f"Topology {grid_id} has {len(root_nodes)} root nodes."
        )

    root = root_nodes[0]

    # Build undirected adjacency list
    adjacency = {}

    for edge in edges.itertuples():
        adjacency.setdefault(edge.from_node, []).append(
            (edge.to_node, edge.edge_id)
        )
        adjacency.setdefault(edge.to_node, []).append(
            (edge.from_node, edge.edge_id)
        )

    # Traverse the network from the root
    visited_nodes = {root}
    queue = [root]

    while queue:
        current_node = queue.pop(0)

        for next_node, edge_id in adjacency.get(current_node, []):

            if next_node in visited_nodes:
                continue

            visited_nodes.add(next_node)
            queue.append(next_node)

            directed_edges.append({
                "grid_id": grid_id,
                "edge_id": edge_id,
                "parent_node": current_node,
                "child_node": next_node
            })

    # Check that all nodes are connected to the root
    if len(visited_nodes) != len(nodes):
        raise ValueError(
            f"Topology {grid_id} is not fully connected."
        )

    # Order the segments within each edge
    for edge in edges.itertuples():

        edge_segments = segments[
            segments["edge_id"] == edge.edge_id
        ].copy()

        # Position is assumed to increase from from_node to to_node
        edge_sequences[(grid_id, edge.edge_id)] = (
            edge_segments.sort_values("position")
        )


# Map each edge to its direction away from the root
directed_edges = pd.DataFrame(directed_edges)

# Reverse segment order when the edge direction is opposite
# to the direction away from the root
for edge in directed_edges.itertuples():

    key = (edge.grid_id, edge.edge_id)
    sequence = edge_sequences[key]

    original_edge = all_edges[
        (all_edges["grid_id"] == edge.grid_id) &
        (all_edges["edge_id"] == edge.edge_id)
    ].iloc[0]

    if edge.parent_node == original_edge["to_node"]:
        sequence = sequence.sort_values("position", ascending=False)

    edge_sequences[key] = sequence


# --------------------------------------------------
# Find transitions between consecutive segments
# --------------------------------------------------

transitions = []

# Map each node to the edge entering it
incoming_edge = {
    (row.grid_id, row.child_node): row.edge_id
    for row in directed_edges.itertuples()
}

for edge in directed_edges.itertuples():

    grid_id = edge.grid_id
    edge_id = edge.edge_id

    current_sequence = edge_sequences[(grid_id, edge_id)]

    # 1. Transitions within the same edge
    keys = [
        (grid_id, row.edge_id, row.position)
        for row in current_sequence.itertuples()
    ]

    for previous_key, current_key in zip(keys[:-1], keys[1:]):

        if previous_key in training_types and current_key in training_types:

            transitions.append({
                "previous_type": training_types[previous_key],
                "current_type": training_types[current_key]
            })

    # 2. Transition from the incoming edge to this edge
    parent_edge_id = incoming_edge.get((grid_id, edge.parent_node))

    if parent_edge_id is not None:

        previous_sequence = edge_sequences[(grid_id, parent_edge_id)]

        if len(previous_sequence) > 0 and len(current_sequence) > 0:

            previous_row = previous_sequence.iloc[-1]
            current_row = current_sequence.iloc[0]

            previous_key = (
                grid_id, parent_edge_id, previous_row["position"]
            )
            current_key = (
                grid_id, edge_id, current_row["position"]
            )

            if previous_key in training_types and current_key in training_types:

                transitions.append({
                    "previous_type": training_types[previous_key],
                    "current_type": training_types[current_key]
                })


transitions = pd.DataFrame(transitions)

print(f"\nNumber of observed transitions: {len(transitions)}")
print(transitions.head())




# --------------------------------------------------
# Step 3.2: Count cable type transitions
# --------------------------------------------------

# All cable types in the complete known dataset
cable_types = sorted(
    known_segments["type_description_raw"].dropna().unique()
)

# Count observed transitions
transition_counts = pd.crosstab(
    transitions["previous_type"],
    transitions["current_type"]
)

# Include all cable types as both rows and columns
transition_counts = transition_counts.reindex(
    index=cable_types,
    columns=cable_types,
    fill_value=0
)


# --------------------------------------------------
# Step 3.3: Estimate probabilities using MLE
# --------------------------------------------------

row_totals = transition_counts.sum(axis=1)

transition_probabilities = transition_counts.div(
    row_totals.replace(0, np.nan),
    axis=0
)

print("\nEstimated transition probabilities:")
print(transition_probabilities.round(3))


# Step 4: Reconstruct the removed cable types
# 4.1: Anvend den estimerede sandsynlighedsmodel på X.
# 4.2: Estimér den mest sandsynlige kabeltype for hver observation.
# 4.3: Gem de rekonstruerede kabeltyper.


# --------------------------------------------------
# Step 4.1: Identify previous segment
# --------------------------------------------------

previous_segment = {}

for edge in directed_edges.itertuples():

    grid_id = edge.grid_id
    edge_id = edge.edge_id

    current_sequence = edge_sequences[(grid_id, edge_id)]

    # Find the edge entering the current edge
    parent_edge_id = incoming_edge.get((grid_id, edge.parent_node))

    for i, row in enumerate(current_sequence.itertuples()):

        current_key = (grid_id, edge_id, row.position)

        if i > 0:
            # Previous segment is on the same edge
            previous_row = list(current_sequence.itertuples())[i - 1]

            previous_key = (
                grid_id, edge_id, previous_row.position
            )

            previous_segment[current_key] = previous_key

        elif parent_edge_id is not None:
            # Previous segment is on the incoming edge
            parent_sequence = edge_sequences[
                (grid_id, parent_edge_id)
            ]

            if len(parent_sequence) > 0:
                previous_row = parent_sequence.iloc[-1]

                previous_key = (
                    grid_id,
                    parent_edge_id,
                    previous_row["position"]
                )

                previous_segment[current_key] = previous_key



# --------------------------------------------------
# Step 4.2: Reconstruct cable types and store probabilities
# --------------------------------------------------

X["predicted_type"] = None
X["previous_type"] = None
X["confidence"] = np.nan

# Store the complete probability distribution for each test segment
probability_results = pd.DataFrame(
    0.0,
    index=X.index,
    columns=cable_types
)

for i, row in X.iterrows():

    current_key = (
        row["grid_id"],
        row["edge_id"],
        row["position"]
    )

    previous_key = previous_segment.get(current_key)

    if previous_key is None:
        continue

    previous_type_value = training_types.get(previous_key)

    if previous_type_value is None:
        continue

    if previous_type_value not in transition_probabilities.index:
        continue

    probabilities = transition_probabilities.loc[previous_type_value]

    # Skip rows without any estimated probabilities
    if probabilities.isna().all():
        continue

    # Store all probabilities
    probability_results.loc[i] = probabilities

    # Most likely cable type
    X.at[i, "previous_type"] = previous_type_value
    X.at[i, "predicted_type"] = probabilities.idxmax()

    # Maximum estimated probability
    X.at[i, "confidence"] = probabilities.max()


# Keep only successfully reconstructed segments
reconstructed = X.dropna(subset=["predicted_type"]).copy()

print(f"Reconstructed: {len(reconstructed)} / {len(X)}")

# --------------------------------------------------
# Step 4.3: Check reconstruction results
# --------------------------------------------------

reconstructed = X.dropna(subset=["predicted_type"]).copy()

print(f"\nTotal test segments: {len(X)}")
print(f"Reconstructed segments: {len(reconstructed)}")
print(f"Not reconstructed: {len(X) - len(reconstructed)}")

print("\nReconstruction examples:")
print(
    reconstructed[
        ["grid_id", "edge_id", "position",
         "previous_type", "predicted_type",
         "type_description_raw"]
    ].head(20)
)

# --------------------------------------------------
# Step 4.4: Evaluate reconstruction
# --------------------------------------------------

accuracy = (
    reconstructed["predicted_type"] ==
    reconstructed["type_description_raw"]
).mean()

print(f"\nReconstruction accuracy: {accuracy * 100:.2f}%")



# 5.1: Antal korrekte
# 5.2: undersøg bias
 #6.3: undersøg MSE
# 5.4: Undersøg konfindens niveau


# Step 5: Evaluate the reconstruction
# 6.1: Accuracy	- Hvor stor en andel af kabeltyperne er korrekt estimeret?
# 6.2: Bias - Er der tendens til at overestimere bestemte kabeltyper?
# 6.3: MSE - Hvor stor er den gennemsnitlige kvadratiske fejl i impedansen? (pas på, da kabeltype er kategorisk variable, men det kan man måske omgås på en smart måde)
# 6.4: Konfidensniveau - Hvor sikker er modellen på sine estimater?
# 6.5: Precision - Hvor ofte er en estimeret kabeltype korrekt?
# 6.6: Confusion matrix - Hvilke kabeltyper forveksler modellen?
# 6.7: Log-loss	Hvor gode er modellens estimerede sandsynligheder?



# --------------------------------------------------
# Step 5.1: Accuracy
# --------------------------------------------------

correct = (
    reconstructed["predicted_type"] ==
    reconstructed["type_description_raw"]
)

number_correct = correct.sum()
number_incorrect = (~correct).sum()

accuracy = correct.mean()

print(f"Correct predictions: {number_correct}")
print(f"Incorrect predictions: {number_incorrect}")
print(f"Accuracy: {accuracy * 100:.2f}%")




# --------------------------------------------------
# Step 5.2: Bias
# --------------------------------------------------

actual_distribution = (
    reconstructed["type_description_raw"]
    .value_counts(normalize=True)
)

predicted_distribution = (
    reconstructed["predicted_type"]
    .value_counts(normalize=True)
)

bias_table = pd.DataFrame({
    "Actual": actual_distribution,
    "Predicted": predicted_distribution
}).fillna(0)

bias_table["Bias"] = (
    bias_table["Predicted"] - bias_table["Actual"]
)

print("\nCable type bias:")
print(bias_table.sort_values("Bias", ascending=False).round(4))




# --------------------------------------------------
# Step 5.3: Calculate MSE
# --------------------------------------------------

# Keep test segments with valid impedance measurements
mse_data = reconstructed[
    reconstructed["r_raw"].notna() &
    reconstructed["x_raw"].notna() &
    (reconstructed["length_m"] > 0)
].copy()

# Map estimated constants to predicted cable types
mse_data["predicted_r_constant"] = (
    mse_data["predicted_type"]
    .map(cable_constants["r_constant"])
)

mse_data["predicted_x_constant"] = (
    mse_data["predicted_type"]
    .map(cable_constants["x_constant"])
)

# Remove cable types without estimated constants
mse_data = mse_data.dropna(
    subset=["predicted_r_constant", "predicted_x_constant"]
)

# Calculate predicted resistance and reactance
mse_data["r_predicted"] = (
    mse_data["predicted_r_constant"] * mse_data["length_m"]
)

mse_data["x_predicted"] = (
    mse_data["predicted_x_constant"] * mse_data["length_m"]
)

# Calculate squared errors
mse_data["r_squared_error"] = (
    mse_data["r_predicted"] - mse_data["r_raw"]
) ** 2

mse_data["x_squared_error"] = (
    mse_data["x_predicted"] - mse_data["x_raw"]
) ** 2

# Calculate MSE
mse_r = mse_data["r_squared_error"].mean()
mse_x = mse_data["x_squared_error"].mean()

#Calculate RMSE
rmse_r = np.sqrt(mse_r)
rmse_x = np.sqrt(mse_x)

print(f"\nMSE resistance: {mse_r:.8f}")
print(f"RMSE resistance: {rmse_r:.8f}")

print(f"\nMSE reactance: {mse_x:.8f}")
print(f"\nRMSE reactance: {rmse_x:.8f}")
print(f"Segments included in MSE: {len(mse_data)}")



# --------------------------------------------------
# Step 5.4: Confidence
# --------------------------------------------------

print("\nConfidence statistics:")
print(reconstructed["confidence"].describe())

print(
    f"\nMean confidence: "
    f"{reconstructed['confidence'].mean() * 100:.2f}%"
)

print(
    f"Correct predictions with confidence above 90%: "
    f"{(
        (reconstructed['confidence'] >= 0.90) & correct
    ).sum()}"
)


# --------------------------------------------------
# Step 5.5: Precision
# --------------------------------------------------


print("\nClassification report:")

print(classification_report(
    reconstructed["type_description_raw"],
    reconstructed["predicted_type"],
    zero_division=0
))



# --------------------------------------------------
# Step 5.6: Confusion matrix
# --------------------------------------------------


cm = confusion_matrix(
    reconstructed["type_description_raw"],
    reconstructed["predicted_type"],
    labels=cable_types
)

confusion_df = pd.DataFrame(
    cm,
    index=cable_types,
    columns=cable_types
)

print("\nConfusion matrix:")
print(confusion_df)



# --------------------------------------------------
# Step 5.7: Log-loss
# --------------------------------------------------


y_prob = probability_results.loc[
    reconstructed.index,
    cable_types
]

y_true = reconstructed["type_description_raw"]

# Check probability sums
probability_sums = y_prob.sum(axis=1)

print("Minimum probability sum:", probability_sums.min())
print("Maximum probability sum:", probability_sums.max())

# Calculate log-loss
logloss = log_loss(
    y_true,
    y_prob,
    labels=cable_types
)

print(f"Log-loss: {logloss:.4f}")


#Step 7: Anvend modellen på ukendte kabeltyper
# 7.1 Anvend modellen på de faktiske kabler med ukendt kabeltype.
# 7.2: Estimér den mest sandsynlige kabeltype.
# 7.3: Beregn kabelernes modstand og reaktans ud fra databladsværdierne og kabellængderne.

# --------------------------------------------------


# --------------------------------------------------
# Step 6: Visualise training and validation results
# --------------------------------------------------

# 6.1: Confusion matrix
fig, ax = plt.subplots(figsize=(12, 10))

im = ax.imshow(confusion_df, cmap="Blues")

ax.set_xticks(range(len(cable_types)))
ax.set_yticks(range(len(cable_types)))
ax.set_xticklabels(cable_types, rotation=45, ha="right")
ax.set_yticklabels(cable_types)
ax.set_xlabel("Predicted cable type")
ax.set_ylabel("Actual cable type")
ax.set_title("Confusion matrix")
fig.colorbar(im, ax=ax, label="Number of segments")
plt.tight_layout()
plt.show()


# 6.2: Estimated vs. actual impedance
comparison_impedance = reconstructed.copy()

comparison_impedance["r_actual"] = (
    comparison_impedance["type_description_raw"]
    .map(cable_constants["r_constant"])
)
comparison_impedance["x_actual"] = (
    comparison_impedance["type_description_raw"]
    .map(cable_constants["x_constant"])
)
comparison_impedance["r_estimated"] = (
    comparison_impedance["predicted_type"]
    .map(cable_constants["r_constant"])
)
comparison_impedance["x_estimated"] = (
    comparison_impedance["predicted_type"]
    .map(cable_constants["x_constant"])
)

comparison_impedance["r_actual"] *= comparison_impedance["length_m"]
comparison_impedance["x_actual"] *= comparison_impedance["length_m"]
comparison_impedance["r_estimated"] *= comparison_impedance["length_m"]
comparison_impedance["x_estimated"] *= comparison_impedance["length_m"]

comparison_impedance = comparison_impedance.dropna(
    subset=["r_actual", "x_actual", "r_estimated", "x_estimated"]
)

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

axes[0].scatter(
    comparison_impedance["r_actual"],
    comparison_impedance["r_estimated"],
    alpha=0.5
)
axes[0].set_xlabel("Actual resistance (Ω)")
axes[0].set_ylabel("Estimated resistance (Ω)")
axes[0].set_title("Actual vs. estimated resistance")
r_min = min(
    comparison_impedance["r_actual"].min(),
    comparison_impedance["r_estimated"].min()
)
r_max = max(
    comparison_impedance["r_actual"].max(),
    comparison_impedance["r_estimated"].max()
)
axes[0].plot([r_min, r_max], [r_min, r_max], "--")

axes[1].scatter(
    comparison_impedance["x_actual"],
    comparison_impedance["x_estimated"],
    alpha=0.5
)
axes[1].set_xlabel("Actual reactance (Ω)")
axes[1].set_ylabel("Estimated reactance (Ω)")
axes[1].set_title("Actual vs. estimated reactance")
x_min = min(
    comparison_impedance["x_actual"].min(),
    comparison_impedance["x_estimated"].min()
)
x_max = max(
    comparison_impedance["x_actual"].max(),
    comparison_impedance["x_estimated"].max()
)
axes[1].plot([x_min, x_max], [x_min, x_max], "--")

plt.tight_layout()
plt.show()


# 6.3: Heatmap of transition probabilities
fig, ax = plt.subplots(figsize=(14, 10))
im = ax.imshow(
    transition_probabilities,
    cmap="Blues",
    vmin=0,
    vmax=1,
    aspect="auto"
)

for i in range(transition_probabilities.shape[0]):
    for j in range(transition_probabilities.shape[1]):
        value = transition_probabilities.iloc[i, j]
        label = f"{value:.2f}" if pd.notna(value) else ""
        ax.text(j, i, label, ha="center", va="center", fontsize=9)

ax.set_xticks(range(len(transition_probabilities.columns)))
ax.set_yticks(range(len(transition_probabilities.index)))
ax.set_xticklabels(transition_probabilities.columns, rotation=45, ha="right")
ax.set_yticklabels(transition_probabilities.index)
ax.set_xlabel("Current cable type")
ax.set_ylabel("Previous cable type")
ax.set_title(r"$P(C_i \mid C_{i-1})$")
fig.colorbar(im, ax=ax, label="Probability")
plt.tight_layout()
plt.show()


# 6.4: Confidence distribution
confidence_values = reconstructed["confidence"].dropna()

plt.figure(figsize=(10, 6))
plt.hist(confidence_values, bins=20, edgecolor="black")
plt.xlabel("Confidence")
plt.ylabel("Number of segments")
plt.title("Confidence distribution of reconstructed cable types")
plt.xlim(0, 1)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# 6.5: Reconstruction accuracy by confidence
comparison = reconstructed.copy()
comparison["correct"] = (
    comparison["predicted_type"] == comparison["type_description_raw"]
)

bins = np.arange(0, 1.1, 0.1)
comparison["confidence_group"] = pd.cut(
    comparison["confidence"],
    bins=bins,
    include_lowest=True
)

confidence_accuracy = (
    comparison.groupby("confidence_group", observed=False)
    .agg(
        accuracy=("correct", "mean"),
        count=("correct", "size")
    )
    .dropna()
)
confidence_accuracy["accuracy"] *= 100

plt.figure(figsize=(10, 6))
plt.bar(
    range(len(confidence_accuracy)),
    confidence_accuracy["accuracy"],
    edgecolor="black"
)
plt.xticks(
    range(len(confidence_accuracy)),
    confidence_accuracy.index.astype(str),
    rotation=45,
    ha="right"
)
plt.xlabel("Confidence interval")
plt.ylabel("Accuracy (%)")
plt.title("Reconstruction accuracy by confidence")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

print("\nReconstruction accuracy by confidence:")
print(confidence_accuracy)
