"""Frozen Llama-3.1-8B mean-pooled, L2-normalized node features (B.3)."""
import torch
from torch.nn import functional as F


class FrozenTextEncoder:
    def __init__(self, model_name="meta-llama/Llama-3.1-8B", device="cuda", max_length=None):
        from transformers import AutoModel, AutoTokenizer
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        self.model.requires_grad_(False)
        if self.model.config.hidden_size != 4096:
            raise ValueError("The shared node embedding space has width 4096")

    @torch.no_grad()
    def __call__(self, texts, batch_size=8):
        if not texts or not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Provide a nonempty natural-language description for every node")
        embeddings = []
        for start in range(0, len(texts), batch_size):
            options = {"padding": True, "return_tensors": "pt", "truncation": self.max_length is not None}
            if self.max_length is not None:
                options["max_length"] = self.max_length
            inputs = self.tokenizer(texts[start:start+batch_size], **options).to(self.device)
            hidden = self.model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            embeddings.append(F.normalize(pooled, dim=-1).cpu())
        return torch.cat(embeddings)


def atom_descriptions(features):
    """OGB categorical atom attributes to text without learned dataset labels."""
    from ogb.utils.features import allowable_features
    symbols = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
               "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
               "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
               "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()
    descriptions = []
    for row in features.tolist():
        atomic = allowable_features["possible_atomic_num_list"][row[0]]
        element = symbols[atomic - 1] if isinstance(atomic, int) and 1 <= atomic <= len(symbols) else "unknown element"
        charge = allowable_features["possible_formal_charge_list"][row[3]]
        hydrogens = allowable_features["possible_numH_list"][row[4]]
        hybridization = allowable_features["possible_hybridization_list"][row[6]]
        aromatic = allowable_features["possible_is_aromatic_list"][row[7]]
        descriptions.append(f"{'Aromatic' if aromatic else 'Non-aromatic'} {element} atom, "
                            f"{hybridization} hybridization, {hydrogens} hydrogens, formal charge {charge}.")
    return descriptions
