"""
VFL Governance Framework with eFLINT Integration

Note: This code is derived from and builds upon the original 
Vertical Federated Learning baseline implementation found in `VFL_baseline_offline.py`.
It has been extended to include dynamic compliance checking using the eFLINT framework.
"""

import pandas as pd
import numpy as np
import time
import sys
import os
import io
import json
import torch
import torch.nn as nn
import torch.optim as optim
from collections import OrderedDict
from sklearn.preprocessing import StandardScaler
from simulation_config import SPEC_DIR, calibrate_cabal_overhead, parse_args, run_repl

# Set seed 0
SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)

args = parse_args()
EFLINT_ENABLED = not args.without_eflint

# Save the CABAL_BOOT_OVERHEAD
if EFLINT_ENABLED:
    CABAL_BOOT_OVERHEAD = calibrate_cabal_overhead(args)
else:
    CABAL_BOOT_OVERHEAD = 0.0
    print("eFLINT is disabled. Skipping Cabal overhead calibration.")

# Load the full RECS dataset
recs_data = pd.read_csv(args.dataset, low_memory = False)

# Drop imputation flag columns (Z-columns) and weight columns (NWEIGHT etc.)
z_cols = [col for col in recs_data.columns if col.startswith('Z')]
weight_cols = [col for col in recs_data.columns if 'WEIGHT' in col.upper()]
recs_data = recs_data.drop(columns=z_cols + weight_cols)

# Drop rows with missing target
recs_data = recs_data.dropna(subset=['TOTALBTU'])

# Define target Variable
median_btu = recs_data['TOTALBTU'].median()
recs_data = recs_data.copy()
recs_data['TARGET'] = (recs_data['TOTALBTU'] > median_btu).astype(int)

# Feature Partitioning

# Company A - Utility Compnay: energy consumption features
company_a_features = [
    'BTUEL',       # electricity use
    'BTUNG',        # natural gas use
    'BTUFO',        # fuel oil use
    'BTULP',        # LPG use
    'WOODBTU',      # wood use
    'PELLETBTU',    # pellet use
]

# Remove target-leaking columns from Company A input
company_a_input = [f for f in company_a_features if f not in ['TOTALBTU', 'TARGET']]

# Company B - Housing Association: Structural/physical building features
company_b_features = [
    'TYPEHUQ',      # housing type (single family, apartment, etc.)
    'YEARMADERANGE',# year of construction range
    'TOTSQFT_EN',   # total square footage
    'BEDROOMS',     # number of bedrooms
    'NCOMBATH',     # number of full bathrooms
    'WALLTYPE',     # wall construction type
    'ROOFTYPE',     # roof material
    'WINFRAME',     # window frame type
    'ADQINSUL',     # adequacy of insulation
    'DRAFTY',       # how drafty the home is
]

# Company C - National Meteorological Insitute: climate/environmental features
company_c_features = [
    'HDD65',        # heating degree days (base 65F)
    'CDD65',        # cooling degree days (base 65F)
    'HDD30YR',      # 30-year average heating degree days
    'CDD30YR',      # 30-year average cooling degree days
    'CLIMATE_REGION_PUB',  # climate region classification
    'IECC_CLIMATE_PUB',    # IECC climate zone
]

# Filter available columns
# Only keep columns that actually exist in the dataset
def filter_available(cols, df):
    available = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"Warning: columns not found and skipped: {missing}")
    return available

company_a_input = filter_available(company_a_input, recs_data)
company_b_features = filter_available(company_b_features, recs_data)
company_c_features = filter_available(company_c_features, recs_data)

#Create Client Datasets
client1_data = recs_data[company_a_input].fillna(0)
client2_data = recs_data[company_b_features].fillna(0)
client3_data = recs_data[company_c_features].fillna(0)
server_labels = recs_data['TARGET']

client_datasets = [client1_data, client2_data, client3_data]

print(f"Company A (Utility):        {client1_data.shape[1]} features, {client1_data.shape[0]} rows")
print(f"Company B (Housing):        {client2_data.shape[1]} features, {client2_data.shape[0]} rows")
print(f"Company C (Meteorological): {client3_data.shape[1]} features, {client3_data.shape[0]} rows")
print(f"Target distribution:\n{server_labels.value_counts()}")

# Configuration
NOF_CLIENTS = 3
TOTAL_ROUNDS = args.rounds
REMOVE_CLIENT_ROUND = -1
ADD_CLIENT_ROUND = -1
SHRINK_SERVER = False
ADD_CLIENT_CLEAN = False
SERVER_CHECKPOINT_PATH = "server_state.pth"
WITHDRAW_CONSENT_ROUND = args.withdraw_consent_round if args.withdraw_consent_round is not None else -1
WITHDRAW_CONSENT_COMPANY = "company-b"
WITHDRAW_CONSENT_DATA = "housing-characteristics-data"

# client to eflint actor and data mapping
CLIENT_MAP = {
    0: "company-a",
    1: "company-b",
    2: "company-c",
}

DATA_MAP = {
    "company-a": "energy-consumption-data",
    "company-b": "housing-characteristics-data",
    "company-c": "climate-data",
}

PURPOSE = "building-energy-consumption-prediction"

active_client_indices = list(range(NOF_CLIENTS))

# eFLINT Compliance Functions

def generate_scenario(round_number: int, active_client_indices: list) -> str:
    """
    Dynamically generates an eFLINT scenario for the given training round.
    Executes the full six-step act chain and queries training-round-authorized
    for each active client.
    """
    # Read and inline all specification files
    spec_files = ["Ontology.eflint", "Consent.eflint", "Participation.eflint", "Init.eflint"]
    spec_content = []
    for filename in spec_files:
        filepath = SPEC_DIR / filename
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
            lines_filtered = [l for l in content.splitlines() if not l.strip().startswith("#require")]
            spec_content.append("\n".join(lines_filtered))

    lines = []
    lines.append("// Specification ")
    for block in spec_content:
        lines.append(block)
        lines.append("")
    lines.append("")
    lines.append("// Scenario")
    lines.append("")
    if round_number != 1:
        lines.append(f"+training-round({round_number}).")
    
    if round_number >= WITHDRAW_CONSENT_ROUND and WITHDRAW_CONSENT_ROUND != -1:
        lines.append("")
        lines.append("// Consent withdrawal simulation")
        lines.append(
            f'withdraw-consent("data-subject", "{WITHDRAW_CONSENT_COMPANY}", '
            f'"{PURPOSE}", "{WITHDRAW_CONSENT_DATA}").'
        )

    # Step 1 - Collect personal data
    lines.append("// Step 1 - Collect personal data")
    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]
        lines.append(
            f'collect-personal-data("{name}", "data-subject", ' 
            f'"{PURPOSE}", {round_number}, "{data}").'
        )

    # Step 2 - Fulfil privacy techniques duty
    lines.append("// Step 2 - Fulfil privacy techniques duty")
    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]
        lines.append(
            f'fulfil-privacy-techniques("{name}", "data-subject", '
            f'{round_number}, "{PURPOSE}", "{data}").'
        )

    # Step 3 - Submit participation requests
    lines.append("")
    lines.append("// Step 3 - Submit participation requests")
    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]
        lines.append(
            f'submit-participation-request("{name}", "company-a", '
            f'{round_number}, "{PURPOSE}", "{data}", "data-subject").'
        )

    # Step 4 - Verify compliance conditions
    lines.append("")
    lines.append("// Step 4 - Verify compliance conditions")
    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]
        lines.append(
            f'verify-compliance-conditions("company-a", "{name}", '
            f'{round_number}, "{PURPOSE}", "{data}").'
        )

    # Step 5 - Authorize training round
    lines.append("")
    lines.append("// Step 5 - Authorize training round")
    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        lines.append(
            f'authorize-training-round("company-a", "{name}", '
            f'{round_number}, "{PURPOSE}").'
        )

    lines.append("")
    lines.append("// Consent validation queries")
    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]
        lines.append(
            f'?Holds(consent("data-subject", "{name}", "{PURPOSE}", "{data}")).'
        )

    # Compliance queries
    lines.append("")
    lines.append("// Compliance queries")
    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        lines.append(
            f'?Holds(training-round-authorized("{name}", '
            f'{round_number}, "{PURPOSE}")).'
        )

    return "\n".join(lines) + "\n"

def generate_expire_scenario(round_number: int, active_client_indices: list) -> str:
    """
    Generates an eFLINT scenario that expires the training round authorisation
    after a completed round.
    """
    lines = [generate_scenario(round_number, active_client_indices)]
    lines.append("// Step 6 - Expire training round")
    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        lines.append(
            f'expire-training-round("company-a", "{name}", '
            f'{round_number}, "{PURPOSE}").'
        )
        lines.append(
            f'?Holds(training-round-authorized("{name}", '
            f'{round_number}, "{PURPOSE}")).'
        )

    return "\n".join(lines) + "\n"

def run_eflint(scenario_content: str, label: str) -> tuple[bool, str, float, float]:
    """
    Writes scenario_content to a temporary file, calls the eFLINT REPL,
    and returns (compliant: bool, raw_output: str)
    """
    t_start = time.perf_counter()
    output, sub_time = run_repl(scenario_content, args)
    total_time = time.perf_counter() - t_start
    reasoning_time = max(0.0, sub_time - CABAL_BOOT_OVERHEAD)
    overhead_time = total_time - sub_time + CABAL_BOOT_OVERHEAD
    return parse_compliance_result(output), output, reasoning_time, overhead_time

def parse_compliance_result(output: str) -> bool:
    """
    Parses eFLINT REPL output.
    Returns True only if all queries succeeded and no duty violations occurred.
    """
    lines = output.split("\n")
    query_results = []

    for line in lines:
        if "query successful" in line:
            query_results.append(True)
        elif "query failed" in line:
            query_results.append(False)

    all_passed = len(query_results) > 0 and all(query_results)

    return all_passed

def check_eflint_compliance(round_number: int, active_client_indices: list) -> tuple[bool, str, float, float]:
    """
    Runs the full eFLINT compliance check for the given round.
    """
    scenario = generate_scenario(round_number, active_client_indices)
    compliant, output, reasoning_time, overhead_time = run_eflint(scenario, label=f"compliance_round_{round_number}")
    query_count = sum("query successful" in line or "query failed" in line for line in output.splitlines())
    if query_count != 2 * len(active_client_indices):
        raise RuntimeError(f"Unexpected eFLINT query output:\n{output}")
    return compliant and "disabled action:" not in output, output, reasoning_time, overhead_time

def expire_eflint_authorization(round_number: int, active_client_indices: list) -> tuple[bool, str, float, float]:
    """
    Runs the expire act after a completed training round.
    """
    scenario = generate_expire_scenario(round_number, active_client_indices)
    compliant, output, reasoning_time, overhead_time = run_eflint(scenario, label=f"expire_round_{round_number}")
    queries = [line for line in output.splitlines() if "query successful" in line or "query failed" in line]
    if (len(queries) != 3 * len(active_client_indices)
            or any("query failed" not in line for line in queries[-len(active_client_indices):])
            or "disabled action:" in output):
        raise RuntimeError(f"eFLINT authorization expiration failed:\n{output}")
    print(f"[eFLINT] Training round {round_number} authorization expired in reconstructed scenario")
    
    return compliant, output, reasoning_time, overhead_time

def run_eflint_diagnostics(round_number: int, active_client_indices: list) -> None:
    """
    Runs diagnostic queries to verify eFLINT preconditions and state.
    Prints a human-readable compliance report.
    """
    spec_files = ["Ontology.eflint", "Consent.eflint", "Participation.eflint", "Init.eflint"]
    spec_content = []
    for filename in spec_files:
        filepath = SPEC_DIR / filename
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
            lines_filtered = [l for l in content.splitlines() if not l.strip().startswith("#require")]
            spec_content.append("\n".join(lines_filtered))

    lines = []
    lines.append("// Specification")
    for block in spec_content:
        lines.append(block)
        lines.append("")
    lines.append("")

    # Act chain execution
    lines.append("// Act chain execution")
    lines.append("")

    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]
        lines.append(f'collect-personal-data("{name}", "data-subject", "{PURPOSE}", {round_number}, "{data}").')

    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]
        lines.append(f'fulfil-privacy-techniques("{name}", "data-subject", {round_number}, "{PURPOSE}", "{data}").')

    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]
        lines.append(f'submit-participation-request("{name}", "company-a", {round_number}, "{PURPOSE}", "{data}", "data-subject").')

    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]
        lines.append(f'verify-compliance-conditions("company-a", "{name}", {round_number}, "{PURPOSE}", "{data}").')

    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        lines.append(f'authorize-training-round("company-a", "{name}", {round_number}, "{PURPOSE}").')
    
    lines.append("")
    lines.append("// Diagnostic queries")
    lines.append("")

    checks = []

    for idx in active_client_indices:
        name = CLIENT_MAP[idx]
        data = DATA_MAP[name]

        # Consent check
        lines.append(f'?Holds(consent("data-subject", "{name}", "{PURPOSE}", "{data}")).')
        checks.append(f"consent for {name}")

        # Personal data collection check
        lines.append(f'?Holds(personal-data-collection("{name}", {round_number}, "data-subject", "{PURPOSE}", "{data}")).')
        checks.append(f"personal-data-collection for {name}")

        # Privacy technique check
        lines.append(f'?Holds(privacy-technique-applied("{name}", {round_number}, "{PURPOSE}", "{data}")).')
        checks.append(f"privacy-technique-applied for {name}")

        # Compliance verified check
        lines.append(f'?Holds(compliance-conditions-verified("{name}", {round_number}, "{PURPOSE}")).')
        checks.append(f"compliance-conditions-verified for {name}")

        # Training authorized check
        lines.append(f'?Holds(training-round-authorized("{name}", {round_number}, "{PURPOSE}")).')
        checks.append(f"training-round-authorized for {name}")

    scenario_content = "\n".join(lines) + "\n"

    _, output, _, _ = run_eflint(scenario_content, label=f"diagnostics_round_{round_number}")

    # Parse and print results
    result_lines = output.split("\n")
    query_outputs = []
    for line in result_lines:
        if "query successful" in line:
            query_outputs.append(True)
        elif "query failed" in line:
            query_outputs.append(False)

    print(f"\n[eFLINT DIAGNOSTICS] Round {round_number}")
    print("-" * 50)
    for i, check in enumerate(checks):
        if i < len(query_outputs):
            status = "HOLDS" if query_outputs[i] else "DOES NOT HOLD"
            print(f"  {status}: {check}")
    print("-" * 50)

# Model Definitions

class ClientModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc = nn.Linear(input_size, 4)

    def forward(self, x):
        return self.fc(x)

class VFLClient():
    def __init__(self, data, learning_rate=0.01, model_state=None, optimiser_state=None):
        
        data_enc = data.copy()

        for col in data_enc.select_dtypes(include=['object', 'string', 'category']).columns:
            data_enc[col] = data_enc[col]. astype('category').cat.codes

        scaler = StandardScaler()
        scaled = scaler.fit_transform(data_enc.values)

        self.data = torch.tensor(scaled).float()
        self.model = ClientModel(data_enc.shape[1])
        if model_state is not None:
            self.model.load_state_dict(model_state)

        self.optimiser = None

    def create_optimiser(self, learning_rate):
        if self.optimiser is None:
            self.optimiser = torch.optim.SGD(
                self.model.parameters(), lr=learning_rate)

    def train_model(self):
        self.embedding = self.model(self.data)
        return serialise_array(self.embedding.detach().numpy())

    def gradient_descent(self, gradients):
        if self.optimiser is None:
            print("Optimiser is not defined.")
            return 

        try:
            self.model.zero_grad()
            # embedding = self.model(self.data)
            self.embedding.backward(torch.from_numpy(gradients.copy()))
            self.optimiser.step()
        except Exception as e:
            print(f"Error occurred: {e}")

class ServerModel(nn.Module):
    def __init__(self, input_size):
        super(ServerModel, self).__init__()
        self.fc = nn.Linear(input_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc(x)
        return self.sigmoid(x)

def serialise_array(array):
    return json.dumps([
        str(array.dtype),
        array.tobytes().decode("latin1"),
        array.shape])
    
def deserialise_array(string, hook=None):
    encoded_data = json.loads(string, object_pairs_hook=hook)
    # logger.info(string, encoded_data)
    dataType = np.dtype(encoded_data[0])
    dataArray = np.frombuffer(encoded_data[1].encode("latin1"), dataType)

    if len(encoded_data) > 2:
        return dataArray.reshape(encoded_data[2])

    return dataArray

def shrink_server_model(old_model: ServerModel, new_input_size: int) -> ServerModel:
    """
    Creates a new ServerModel with new_input_size and copies over the weights
    for the inputs that still exist
    """
    new_model = ServerModel(new_input_size)

    with torch.no_grad():
        old_weight = old_model.fc.weight.data
        old_bias = old_model.fc.bias.data

        new_model.fc.weight.data = old_weight[:, :new_input_size]
        new_model.fc.bias.data = old_bias

    return new_model


class VFLServer():
    def __init__(self, labels):
        self.model = ServerModel(4 * NOF_CLIENTS)  # Assuming each client outputs 4 features
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self.criterion = nn.BCELoss()
        self.labels = torch.tensor(labels.values).float().unsqueeze(1)

    def aggregate_fit(self, results):
        try:
            embedding_results = [
                torch.from_numpy(embedding.copy())
                for embedding in results
            ]
        except Exception as e:
            print(f"Converting the results to torch failed: {e}")

        try:
            embeddings_aggregated = torch.cat(embedding_results, dim=1)
            embedding_server = embeddings_aggregated.detach().requires_grad_()
            output = self.model(embedding_server)
            loss = self.criterion(output, self.labels)
            loss.backward()

            self.optimizer.step()
            self.optimizer.zero_grad()
        except Exception as e:
            print(f"Running gradient descent failed: {e}")

        try:
            grads = embedding_server.grad.split([4]*NOF_CLIENTS, dim=1)
            np_gradients = [serialise_array(grad.numpy()) for grad in grads]
        except Exception as e:
            print(f"Converting the gradients failed: {e}")

        with torch.no_grad():
            correct = 0
            output = self.model(embedding_server)
            predicted = (output > 0.5).float()

            correct += (predicted == self.labels).sum().item()

            accuracy = correct / len(self.labels) * 100

        data = []
        data.append({"accuracy": accuracy, "gradients": np_gradients})

        print(f"Accuracy achieved: {accuracy}")

        return data
    
    def save_state(self, filepath):
        """Save the state dicts for both model and optimizer to disk."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }, filepath)
        print(f"Server state saved to {filepath}")

    def load_state(self, filepath):
        """Load the state dicts for both model and optimizer from disk."""
        state = torch.load(filepath)
        self.model.load_state_dict(state['model_state_dict'])
        self.optimizer.load_state_dict(state['optimizer_state_dict'])
        print(f"Server state loaded from {filepath}")

# define clients
all_clients = []
for client_data in client_datasets[:NOF_CLIENTS]:
    client = VFLClient(client_data)
    all_clients.append(client)

clients = all_clients[:NOF_CLIENTS] # the active clients

vfl_server = VFLServer(server_labels)

train_results = []

# Initialize metrics before Training loop
total_start = time.perf_counter()
total_vfl_time = 0.0
total_reasoning_time = 0.0
total_infrastructure_time = 0.0

# Training loop
for round_idx in range(TOTAL_ROUNDS):
    round_number = round_idx + 1

    print("--------------------------------------------------")
    print(f"Round {round_number}")

    # Start Infrastructure timer
    t_infrastructure_start = time.perf_counter()

    # Client add/remove
    if round_idx == REMOVE_CLIENT_ROUND:
        if NOF_CLIENTS > 1:
            NOF_CLIENTS -= 1
            clients.pop()
            active_client_indices.pop()
            print(f"Client removed. Number of clients is now {NOF_CLIENTS}.")
        else:
            print("Cannot remove more clients.")

        print("Saving server state before modification...")
        vfl_server.save_state(SERVER_CHECKPOINT_PATH)
        vfl_server = VFLServer(server_labels)

        if SHRINK_SERVER:
            print(f"Shrinking server model for {NOF_CLIENTS}...")
            # Shrink the server model to match the new number of clients
            old_model = vfl_server.model
            # Each client outputs 4 features
            vfl_server.model = shrink_server_model(old_model, 4*NOF_CLIENTS)
        else:
            print(f"Reinstantiating server for {NOF_CLIENTS}...")
            vfl_server = VFLServer(server_labels)
        
    if round_idx == ADD_CLIENT_ROUND:
        if NOF_CLIENTS < 3:
            NOF_CLIENTS += 1
            
            if ADD_CLIENT_CLEAN:
                print(f"Reinstantiating client {NOF_CLIENTS-1}")
                all_clients[NOF_CLIENTS-1] = VFLClient(client_datasets[NOF_CLIENTS-1])

            clients.append(all_clients[NOF_CLIENTS-1])  
            active_client_indices.append(NOF_CLIENTS - 1)
            print(f"Client added. Number of clients is now {NOF_CLIENTS}.")
        else:
            print("Cannot add more clients.")

        if os.path.isfile(SERVER_CHECKPOINT_PATH):
            
            print("Loading server state before modification...")
            vfl_server = VFLServer(server_labels)  
            vfl_server.load_state(SERVER_CHECKPOINT_PATH)
        else:
            print(f"Reinstantiating server for {NOF_CLIENTS}...")
            vfl_server = VFLServer(server_labels)

    total_infrastructure_time += (time.perf_counter() - t_infrastructure_start)

    #eFLINT compliance
    round_reasoning_time = 0.0
    round_infra_time = 0.0

    if EFLINT_ENABLED:
        print(f" [eFLINT] Running compliance check for round {round_number}")

        compliant, eflint_output, r_time, infra_time = check_eflint_compliance(round_number, active_client_indices)
        
        round_reasoning_time += r_time
        round_infra_time += infra_time

        #Runs only for round 1 to verify normative state
        if round_number == 1:
            run_eflint_diagnostics(round_number, active_client_indices)

        if not compliant:
            print(f" [eFLINT] COMPLIANCE VIOLATION in round {round_number}. Training blocked.")
            print(f" [eFLINT] Output:\n{eflint_output}")
            train_results.append({
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                "train_round": round_number,
                "accuracy": None,
                "clients": NOF_CLIENTS,
                "compliant": False, 
                "reasoning_time_s": round(round_reasoning_time, 4),
                "infrastructure_time_s": round(round_infra_time, 4),
                "vfl_time_s": 0.0
            })
            total_reasoning_time += round_reasoning_time
            total_infrastructure_time += round_infra_time
            continue

        print(f" [eFLINT] Compliance check passed.")

    # Start VFL Timer
    t_vfl_start = time.perf_counter()
    
    #  1. Clients compute embeddings
    results = []
    for client in clients:
        results.append(client.train_model())

    # deserialise_array(embeddings[2])
    deserialized_results = [deserialise_array(embedding) for embedding in results]

    # 2. Server aggregates embeddings and returns accuracy and gradients
    data = vfl_server.aggregate_fit(deserialized_results)

    # print(data[-1].keys())
    print(data[-1]['accuracy'])

    gradients = data[-1]['gradients']

    # 3. backpropagate gradients to clients

    for i, vfl_client in enumerate(clients):
        vfl_client.create_optimiser(0.05)

        vfl_client.gradient_descent(deserialise_array(gradients[i]))
    
    round_vfl_time = time.perf_counter() - t_vfl_start
    total_vfl_time += round_vfl_time
    
    # eFLINT expire authorization
    if EFLINT_ENABLED:
        _, _, r_time_exp, infra_time_exp = expire_eflint_authorization(round_number, active_client_indices)
        round_reasoning_time += r_time_exp
        round_infra_time += infra_time_exp
    
    total_reasoning_time += round_reasoning_time
    total_infrastructure_time += round_infra_time

    train_results.append({
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_round": round_number,
        "accuracy": data[-1]['accuracy'],
        "clients": NOF_CLIENTS,
        "compliant": True if EFLINT_ENABLED else None,
        "reasoning_time_s": round(round_reasoning_time, 4),
        "infrastructure_time_s": round(round_infra_time, 4),
        "vfl_time_s": round(round_vfl_time, 4)
    })

# Time results
total_duration = time.perf_counter() - total_start

print(f"\nTotal training time: {total_duration:.2f}s")
print(f"Total pure VFL training: {total_vfl_time:.2f}s")
print(f"Total eFLINT Reasoning: {total_reasoning_time:.2f}s")
print(f"Total Infrastructure (I/O): {total_infrastructure_time:.2f}s")

args.output_dir.mkdir(parents=True, exist_ok=True)

payload = {
    "metadata": {
        "total_rounds": TOTAL_ROUNDS,
        "eflint_enabled": EFLINT_ENABLED,
        "REMOVE_CLIENT_ROUND": REMOVE_CLIENT_ROUND,
        "SHRINK_SERVER": SHRINK_SERVER,
        "ADD_CLIENT_ROUND": ADD_CLIENT_ROUND,
        "ADD_CLIENT_CLEAN": ADD_CLIENT_CLEAN,
        "total_training_time_s": round(total_duration, 4),
        "total_vfl_time_s": round(total_vfl_time, 4),
        "total_reasoning_time_s": round(total_reasoning_time, 4),
        "total_infrastructure_time_s": round(total_infrastructure_time, 4),
        "avg_reasoning_time_per_round_s": round(total_reasoning_time / TOTAL_ROUNDS, 4),
        "avg_infra_time_per_round_s": round(total_infrastructure_time / TOTAL_ROUNDS, 4),
    },
    "results": train_results
}

filename = args.output_dir / f"vfl_test_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
print(f"Saving to file {filename}")
with open(filename, "w") as f:
    json.dump(payload, f, indent=2)