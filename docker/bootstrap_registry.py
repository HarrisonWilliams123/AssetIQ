from pathlib import Path
import json
import mlflow
from mlflow import MlflowClient

root = Path('/app')
db = root / 'mlflow.db'
if db.exists():
    raise RuntimeError('Refusing to overwrite a registry database')
snapshot = json.loads((root / 'registry_snapshot.json').read_text())
if snapshot['version'] != 1 or snapshot['name'] != 'AssetIQ_C01_CUDA_Experimental':
    raise RuntimeError('Unexpected pinned replica identity')
uri = f'sqlite:///{db.as_posix()}'
mlflow.set_tracking_uri(uri)
mlflow.set_registry_uri(uri)
client = MlflowClient()
client.create_registered_model(snapshot['name'], description='Isolated experimental CT01 replica; not production approved')
source = (root / 'registry_model').as_uri()
tags = dict(snapshot['tags'])
tags['replica_of_model_id'] = snapshot['source_model_id']
tags['replica_of_run_id'] = snapshot['source_run_id']
tags['deployment_replica'] = 'CT01'
mv = client.create_model_version(name=snapshot['name'], source=source, tags=tags,
    description='Exact verified PK01 model bytes with Linux path normalization only; experimental replica')
assert str(mv.version) == str(snapshot['version'])
assert client.get_model_version(snapshot['name'], str(mv.version)).tags['production_approved'] == 'false'
print('Created isolated registry replica', snapshot['name'], mv.version)
