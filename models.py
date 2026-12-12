from pathlib import Path
import hashlib, urllib.request, tempfile
ROOT=Path(__file__).resolve().parent/'models'
HASH={'hand_landmarker':'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1','pose_landmarker_full':'5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1','pose_landmarker_lite':'59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a'}
def model(key):
    ROOT.mkdir(exist_ok=True)
    path=ROOT/(key+'.task')
    if not path.exists():
        url=f'https://storage.googleapis.com/mediapipe-models/{key.split("_")[0]}_landmarker/{key}/float16/1/{key}.task'
        with urllib.request.urlopen(url,timeout=90) as f: data=f.read()
        if hashlib.sha256(data).hexdigest()!=HASH[key]: raise ValueError('模型校验失败 '+key)
        with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as f: f.write(data)
        Path(f.name).replace(path)
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=HASH[key]: raise ValueError('模型校验失败 '+str(path))
    return data
if __name__=='__main__':
    for k in HASH: print(k,len(model(k)))
