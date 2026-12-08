import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


#Step 1: Load filer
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
# Step 2: Split data (90/10)
# --------------------------------------------------

# 2.1: Split known segments into training and test data

Y, X = train_test_split(
    known_segments,
    test_size=0.2,
    random_state=50,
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


#Step 3: Estimér sandsynlighedsmodellen. 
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


#Step 4: Rekonstruér de fjernede kabeltype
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


#Step 5/6: Sammenlign det rekonstruerede data med det originale data
# 5.1: Antal korrekte
# 5.2: undersøg bias
 #6.3: undersøg MSE
# 5.4: Undersøg konfindens niveau


#Step 5/6: Evaluér rekonstruktionen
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

from sklearn.metrics import classification_report

print("\nClassification report:")

print(classification_report(
    reconstructed["type_description_raw"],
    reconstructed["predicted_type"],
    zero_division=0
))



# --------------------------------------------------
# Step 5.6: Confusion matrix
# --------------------------------------------------

from sklearn.metrics import confusion_matrix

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

from sklearn.metrics import log_loss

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


print("\nTime to use the model :)")
print("\n")
#Step 7: Anvend modellen på ukendte kabeltyper
# 7.1 Anvend modellen på de faktiske kabler med ukendt kabeltype.
# 7.2: Estimér den mest sandsynlige kabeltype.
# 7.3: Beregn kabelernes modstand og reaktans ud fra databladsværdierne og kabellængderne.

# --------------------------------------------------
# Step 7.1: Identify unknown segments
# --------------------------------------------------

# Identify unknown segments
unknown_mask = (
    (all_segments["type_description_raw"] == "Asset") |
    (all_segments["description_status"] == "unknown") |
    (all_segments["type_description_raw"].isna())
)

# Create a lookup for every segment
index_by_key = {
    (row.grid_id, row.edge_id, row.position): idx
    for idx, row in all_segments.iterrows()
}

unknown_by_key = {
    (row.grid_id, row.edge_id, row.position): is_unknown
    for row, is_unknown in zip(
        all_segments.itertuples(),
        unknown_mask
    )
}

actual_type_by_key = {
    (row.grid_id, row.edge_id, row.position): row.type_description_raw
    for row in all_segments.itertuples()
}

# Store reconstructed types
all_segments["predicted_type"] = None
all_segments["previous_type"] = None
all_segments["confidence"] = np.nan

# Known types are retained; unknown types will be reconstructed
all_segments["reconstructed_type"] = np.where(
    unknown_mask,
    None,
    all_segments["type_description_raw"]
)

# Store probability distributions for unknown segments
probability_results_unknown = pd.DataFrame(
    np.nan,
    index=all_segments.index,
    columns=cable_types
)


# --------------------------------------------------
# Step 7.2: Reconstruct unknown cable types
# --------------------------------------------------

# Stores both known and reconstructed types
resolved_types = {}

for edge in directed_edges.itertuples():

    grid_id = edge.grid_id
    edge_id = edge.edge_id

    current_sequence = edge_sequences[(grid_id, edge_id)]

    for row in current_sequence.itertuples():

        current_key = (grid_id, edge_id, row.position)
        current_idx = index_by_key[current_key]

        # If cable type is already known, retain it
        if not unknown_by_key[current_key]:

            resolved_types[current_key] = (
                actual_type_by_key[current_key]
            )

            continue

        # Find previous segment
        previous_key = previous_segment.get(current_key)

        if previous_key is None:
            continue

        # Get the known or previously reconstructed type
        previous_type_value = resolved_types.get(previous_key)

        if previous_type_value is None:
            continue

        if previous_type_value not in transition_probabilities.index:
            continue

        probabilities = transition_probabilities.loc[
            previous_type_value
        ]

        # Skip if no probabilities are available
        if probabilities.isna().all():
            continue

        # Most likely cable type
        predicted_type = probabilities.idxmax()
        confidence = probabilities.max()

        # Store results
        all_segments.at[current_idx, "previous_type"] = (
            previous_type_value
        )

        all_segments.at[current_idx, "predicted_type"] = (
            predicted_type
        )

        all_segments.at[current_idx, "reconstructed_type"] = (
            predicted_type
        )

        all_segments.at[current_idx, "confidence"] = confidence

        probability_results_unknown.loc[current_idx] = probabilities

        # Make reconstructed type available to the next segment
        resolved_types[current_key] = predicted_type


# --------------------------------------------------
# Step 7.2: Check reconstruction results
# --------------------------------------------------

unknown_results = all_segments.loc[unknown_mask].copy()

reconstructed_unknown = unknown_results.dropna(
    subset=["predicted_type"]
).copy()

print("\nUnknown cable reconstruction:")
print(f"Total unknown segments: {len(unknown_results)}")
print(f"Reconstructed: {len(reconstructed_unknown)}")
print(
    f"Not reconstructed: "
    f"{len(unknown_results) - len(reconstructed_unknown)}"
)

print("\nReconstruction examples:")
print(
    reconstructed_unknown[
        [
            "grid_id",
            "edge_id",
            "position",
            "previous_type",
            "predicted_type",
            "confidence"
        ]
    ].head(20)
)

# --------------------------------------------------
# Step 7.3: Calculate estimated impedance
# --------------------------------------------------

# Map cable constants to reconstructed cable types
all_segments["r_constant_estimated"] = (
    all_segments["reconstructed_type"]
    .map(cable_constants["r_constant"])
)

all_segments["x_constant_estimated"] = (
    all_segments["reconstructed_type"]
    .map(cable_constants["x_constant"])
)

all_segments["z_constant_estimated"] = (
    all_segments["reconstructed_type"]
    .map(cable_constants["z_constant"])
)

# Calculate total resistance, reactance and impedance
all_segments["r_estimated"] = (
    all_segments["r_constant_estimated"] *
    all_segments["length_m"]
)

all_segments["x_estimated"] = (
    all_segments["x_constant_estimated"] *
    all_segments["length_m"]
)

all_segments["z_estimated"] = (
    all_segments["z_constant_estimated"] *
    all_segments["length_m"]
)

# Extract unknown cable results
unknown_results = all_segments.loc[unknown_mask].copy()

print("\nEstimated impedance:")
print(
    unknown_results[
        [
            "grid_id",
            "edge_id",
            "position",
            "length_m",
            "predicted_type",
            "r_estimated",
            "x_estimated",
            "z_estimated"
        ]
    ].head(20)
)



#Step 8: Visualisér resultaterne
# 8.1 Fordeling af estimerede kabeltyper.
# 8.2: Estimeret impedans vs. faktisk impedans.
# 8.3: heatmap af overgangssandsynlighederne mellem kabeltyperne.
# 8.4: Tegne en topoologi med farver på kablerne, hvor farven repræsenterer kabeltypen, fra før og efter rekonstruktionen.
# 8..... whatever makes sense visualize
#Mappe med flest entries: 3715


# --------------------------------------------------
# Step 8.1: Distribution of known and estimated cable types
# --------------------------------------------------

# Count known cable types
known_counts = (
    known_segments["type_description_raw"]
    .value_counts()
)

estimated_types = unknown_results.dropna(subset=["predicted_type"])

# Count estimated cable types
estimated_counts = (
    unknown_results["predicted_type"]
    .dropna()
    .value_counts()
)

# Combine all cable types
all_types = sorted(
    set(known_counts.index) | set(estimated_counts.index)
)

comparison = pd.DataFrame({
    "Known": known_counts.reindex(all_types, fill_value=0),
    "Estimated": estimated_counts.reindex(all_types, fill_value=0)
})

# Convert to percentages
comparison_percentage = (
    comparison.div(comparison.sum(axis=0), axis=1) * 100
)

# Plot
comparison_percentage.plot(
    kind="bar",
    figsize=(13, 6),
    width=0.8
)

plt.xlabel("Cable type")
plt.ylabel("Percentage (%)")
plt.title("Distribution of known and estimated cable types")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Segment type")
plt.tight_layout()
plt.show()


total_unknown = len(unknown_results)
reconstructed_count = len(estimated_types)
not_reconstructed = total_unknown - reconstructed_count

coverage = reconstructed_count / total_unknown * 100

print(f"Total unknown segments: {total_unknown}")
print(f"Reconstructed segments: {reconstructed_count}")
print(f"Not reconstructed: {not_reconstructed}")
print(f"Reconstruction coverage: {coverage:.2f}%")

not_reconstructed = unknown_results[
    unknown_results["predicted_type"].isna()
]

print(
    not_reconstructed[
        ["grid_id", "edge_id", "position",
         "type_description_raw", "description_status",
         "previous_type"]
    ].head(20)
)

# Undersøg om de ikke-rekonstruerede segmenter har en forgænger
not_reconstructed = unknown_results[
    unknown_results["predicted_type"].isna()
].copy()

not_reconstructed["previous_key"] = [
    previous_segment.get((row.grid_id, row.edge_id, row.position))
    for row in not_reconstructed.itertuples()
]

print("Fordeling efter position:")
print(not_reconstructed["position"].value_counts().sort_index())

print("\nHar en forgænger i previous_segment:")
print(not_reconstructed["previous_key"].notna().value_counts())


# --------------------------------------------------
# Step 8.2: Estimated vs. actual impedance
# --------------------------------------------------

# Only use correctly reconstructed test segments
comparison_impedance = reconstructed.copy()

# Actual cable constants
comparison_impedance["r_actual"] = (
    comparison_impedance["type_description_raw"]
    .map(cable_constants["r_constant"])
)

comparison_impedance["x_actual"] = (
    comparison_impedance["type_description_raw"]
    .map(cable_constants["x_constant"])
)

# Estimated cable constants
comparison_impedance["r_estimated"] = (
    comparison_impedance["predicted_type"]
    .map(cable_constants["r_constant"])
)

comparison_impedance["x_estimated"] = (
    comparison_impedance["predicted_type"]
    .map(cable_constants["x_constant"])
)

# Calculate total resistance and reactance using cable length
comparison_impedance["r_actual"] *= comparison_impedance["length_m"]
comparison_impedance["x_actual"] *= comparison_impedance["length_m"]

comparison_impedance["r_estimated"] *= comparison_impedance["length_m"]
comparison_impedance["x_estimated"] *= comparison_impedance["length_m"]

# Remove incomplete observations
comparison_impedance = comparison_impedance.dropna(
    subset=["r_actual", "x_actual", "r_estimated", "x_estimated"]
)

# --------------------------------------------------
# Plot actual vs. estimated resistance and reactance
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# Resistance
axes[0].scatter(
    comparison_impedance["r_actual"],
    comparison_impedance["r_estimated"],
    alpha=0.5
)

axes[0].set_xlabel("Actual resistance (Ω)")
axes[0].set_ylabel("Estimated resistance (Ω)")
axes[0].set_title("Actual vs. estimated resistance")

# Perfect prediction line
r_min = min(
    comparison_impedance["r_actual"].min(),
    comparison_impedance["r_estimated"].min()
)
r_max = max(
    comparison_impedance["r_actual"].max(),
    comparison_impedance["r_estimated"].max()
)

axes[0].plot([r_min, r_max], [r_min, r_max], "--")

# Reactance
axes[1].scatter(
    comparison_impedance["x_actual"],
    comparison_impedance["x_estimated"],
    alpha=0.5
)

axes[1].set_xlabel("Actual reactance (Ω)")
axes[1].set_ylabel("Estimated reactance (Ω)")
axes[1].set_title("Actual vs. estimated reactance")

# Perfect prediction line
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

# --------------------------------------------------
# Calculate error metrics
# --------------------------------------------------

for parameter in ["r", "x"]:

    actual = comparison_impedance[f"{parameter}_actual"]
    estimated = comparison_impedance[f"{parameter}_estimated"]

    mse = np.mean((actual - estimated) ** 2)
    rmse = np.sqrt(mse)

    print(f"\n{parameter.upper()}:")
    print(f"MSE:  {mse:.8f}")
    print(f"RMSE: {rmse:.8f}")


# --------------------------------------------------
# Step 8.3: Heatmap of transition probabilities
# --------------------------------------------------

import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(14, 10))

im = ax.imshow(
    transition_probabilities,
    cmap="Blues",
    vmin=0,
    vmax=1,
    aspect="auto"
)

# Add probability values
for i in range(transition_probabilities.shape[0]):
    for j in range(transition_probabilities.shape[1]):

        value = transition_probabilities.iloc[i, j]

        if pd.notna(value):
            label = f"{value:.2f}"
        else:
            label = ""

        ax.text(
            j, i,
            label,
            ha="center",
            va="center",
            fontsize=9
        )

# Axis labels
ax.set_xticks(range(len(transition_probabilities.columns)))
ax.set_yticks(range(len(transition_probabilities.index)))

ax.set_xticklabels(
    transition_probabilities.columns,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(transition_probabilities.index)

ax.set_xlabel("Current cable type")
ax.set_ylabel("Previous cable type")

ax.set_title(r"$P(C_i \mid C_{i-1})$")

# Colorbar
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Probability")

plt.tight_layout()
plt.show()




import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# --------------------------------------------------
# Step 8.4.1: Select topology
# --------------------------------------------------

grid_id = "3715"

grid_nodes = all_nodes[all_nodes["grid_id"] == grid_id].copy()
grid_edges = all_edges[all_edges["grid_id"] == grid_id].copy()
grid_segments = all_segments[all_segments["grid_id"] == grid_id].copy()


# --------------------------------------------------
# Step 8.4.2: Build topology graph
# --------------------------------------------------

G = nx.Graph()

for row in grid_nodes.itertuples():
    G.add_node(
        row.node_id,
        node_kind=row.node_kind,
        is_root=row.is_root
    )

for row in grid_edges.itertuples():
    G.add_edge(
        row.from_node,
        row.to_node,
        edge_id=row.edge_id
    )




# --------------------------------------------------
# Step 8.4.3: Calculate hierarchical positions
# --------------------------------------------------

root_node = grid_nodes.loc[
    grid_nodes["is_root"] == 1, "node_id"
].iloc[0]

depths = nx.single_source_shortest_path_length(G, root_node)

levels = {}
for node, depth in depths.items():
    levels.setdefault(depth, []).append(node)

pos = {}

for depth, nodes_at_depth in levels.items():
    nodes_at_depth = sorted(nodes_at_depth)
    x_positions = np.linspace(-1, 1, len(nodes_at_depth))

    for node, x in zip(nodes_at_depth, x_positions):
        pos[node] = (x, -depth)


# --------------------------------------------------
# Step 8.4.4: Define cable type colors
# --------------------------------------------------

cable_types = sorted(
    grid_segments.loc[
        ~grid_segments["type_description_raw"].isin(["Asset", "unknown"]) &
        grid_segments["type_description_raw"].notna(),
        "type_description_raw"
    ].unique()
)

colors = plt.cm.nipy_spectral(
    np.linspace(0, 1, max(len(cable_types), 1))
)

type_colors = dict(zip(cable_types, colors))

unknown_color = "lightgray"
root_color = "red"


# --------------------------------------------------
# Step 8.4.5: Plot topology
# --------------------------------------------------

def plot_topology(state):

    fig, ax = plt.subplots(figsize=(18, 12))

    # Draw cable segments
    for edge in grid_edges.itertuples():

        x1, y1 = pos[edge.from_node]
        x2, y2 = pos[edge.to_node]

        edge_segments = (
            grid_segments[
                grid_segments["edge_id"] == edge.edge_id
            ]
            .sort_values("position")
        )

        if edge_segments.empty:
            ax.plot(
                [x1, x2], [y1, y2],
                color=unknown_color,
                linewidth=2
            )
            continue

        lengths = edge_segments["length_m"].to_numpy(dtype=float)

        if (
            not np.all(np.isfinite(lengths)) or
            np.any(lengths <= 0) or
            lengths.sum() <= 0
        ):
            lengths = np.ones(len(edge_segments))

        proportions = lengths / lengths.sum()
        start = 0

        for (_, segment), proportion in zip(
            edge_segments.iterrows(), proportions
        ):

            end = start + proportion

            xa = x1 + start * (x2 - x1)
            ya = y1 + start * (y2 - y1)

            xb = x1 + end * (x2 - x1)
            yb = y1 + end * (y2 - y1)

            if state == "before":
                cable_type = segment["type_description_raw"]

            else:
                cable_type = segment["reconstructed_type"]

            if pd.isna(cable_type) or cable_type in ["Asset", "unknown"]:
                color = unknown_color
            else:
                color = type_colors.get(cable_type, unknown_color)

            ax.plot(
                [xa, xb], [ya, yb],
                color=color,
                linewidth=2.5,
                solid_capstyle="butt"
            )

            start = end

    # Draw nodes
    node_markers = {
        "consumer_group": "o",
        "junction_box": "s",
        "substation": "^"
    }

    for node_kind, marker in node_markers.items():

        node_ids = grid_nodes.loc[
            (grid_nodes["node_kind"] == node_kind) &
            (grid_nodes["node_id"] != root_node),
            "node_id"
        ]

        if len(node_ids) > 0:
            nx.draw_networkx_nodes(
                G, pos,
                nodelist=node_ids.tolist(),
                node_color="dimgray",
                node_size=20,
                node_shape=marker,
                ax=ax
            )

    # Highlight root node
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=[root_node],
        node_color=root_color,
        node_size=130,
        node_shape="s",
        ax=ax
    )

    # Add node IDs
    nx.draw_networkx_labels(
        G, pos,
        font_size=6,
        ax=ax
    )

    # Legend
    legend_elements = [
        Patch(facecolor=type_colors[t], label=t)
        for t in cable_types
    ]

    legend_elements.extend([
        Patch(facecolor=unknown_color, label="Unknown"),
        Line2D(
            [0], [0],
            marker="s",
            color="w",
            markerfacecolor=root_color,
            markersize=10,
            label="Root node"
        )
    ])

    ax.legend(
        handles=legend_elements,
        title="Cable types",
        loc="upper left",
        bbox_to_anchor=(1.01, 1)
    )

    title = "Before reconstruction" if state == "before" else "After reconstruction"

    ax.set_title(f"Grid {grid_id} - {title}")
    ax.axis("off")

    plt.tight_layout()


# --------------------------------------------------
# Step 8.4.6: Plot before and after reconstruction
# --------------------------------------------------

plot_topology("before")
plot_topology("after")

plt.show()



# --------------------------------------------------
# Step 8.5: Plot confidence distribution
# --------------------------------------------------

confidence_values = reconstructed_unknown["confidence"].dropna()

plt.figure(figsize=(10, 6))

plt.hist(
    confidence_values,
    bins=20,
    edgecolor="black"
)

plt.xlabel("Confidence")
plt.ylabel("Number of segments")
plt.title("Confidence distribution of reconstructed cable types")

plt.xlim(0, 1)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# Summary statistics
print("Mean confidence:", confidence_values.mean())
print("Median confidence:", confidence_values.median())
print("Minimum confidence:", confidence_values.min())
print("Maximum confidence:", confidence_values.max())


# --------------------------------------------------
# Step 8.6: Plot reconstruction coverage
# --------------------------------------------------

total_unknown = len(unknown_results)
reconstructed_count = unknown_results["predicted_type"].notna().sum()
not_reconstructed_count = total_unknown - reconstructed_count

coverage = reconstructed_count / total_unknown * 100
not_covered = not_reconstructed_count / total_unknown * 100

labels = ["Reconstructed", "Not reconstructed"]
values = [coverage, not_covered]

plt.figure(figsize=(8, 6))

bars = plt.bar(
    labels,
    values,
    edgecolor="black"
)

for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center",
        fontsize=11
    )

plt.ylabel("Percentage (%)")
plt.title("Cable type reconstruction coverage")
plt.ylim(0, 110)
plt.tight_layout()
plt.show()


print(f"Total unknown segments: {total_unknown}")
print(f"Reconstructed segments: {reconstructed_count}")
print(f"Not reconstructed: {not_reconstructed_count}")
print(f"Reconstruction coverage: {coverage:.2f}%")



# --------------------------------------------------
# Step 8.7: Reconstruction accuracy by confidence
# --------------------------------------------------

comparison = reconstructed.copy()

# Determine whether each prediction is correct
comparison["correct"] = (
    comparison["predicted_type"] ==
    comparison["type_description_raw"]
)

# Divide confidence into intervals
bins = np.arange(0, 1.1, 0.1)

comparison["confidence_group"] = pd.cut(
    comparison["confidence"],
    bins=bins,
    include_lowest=True
)

# Calculate accuracy and number of predictions per interval
confidence_accuracy = (
    comparison.groupby("confidence_group", observed=False)
    .agg(
        accuracy=("correct", "mean"),
        count=("correct", "size")
    )
    .dropna()
)

# Convert accuracy to percentage
confidence_accuracy["accuracy"] *= 100

# Plot accuracy by confidence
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


# Print results
print(confidence_accuracy)



### FEJL!!!
# kan ikke forudse hvis kabler ligger som root, eller andet i den stil
# Modellen kan ikke estimere overgange, der ikke er observeret i træningsdata
# Fejl eller manglende estimater kan forplante sig gennem sammenhængende ukendte segmente
# kan ikke hvis X-X-X