import os


def load_dotenv(dotenv_path=None):
    """Load key=value pairs from a .env file into os.environ if not already set."""
    candidates = []
    if dotenv_path:
        candidates.append(dotenv_path)
    cwd = os.getcwd()
    for base in [cwd, os.path.dirname(cwd), os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))]:
        p = os.path.join(base, '.env')
        if p not in candidates:
            candidates.append(p)

    for path in candidates:
        if os.path.isfile(path):
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#') or '=' not in line:
                        continue
                    key, val = line.split('=', 1)
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = val
            return path
    return None
