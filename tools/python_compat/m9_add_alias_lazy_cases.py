from pathlib import Path
import json
path=Path("tests/python_compat/cases.json")
manifest=json.loads(path.read_text(encoding="utf-8"))
sources=[
 ("m9_alias_type_name", "type MyInt = int\nprint(type(MyInt).__name__,MyInt.__name__)"),
 ("m9_alias_forward", "type Alias = Later\nLater = [7,8]\nprint(Alias.__name__,Alias.__value__)"),
 ("m9_alias_lazy", "type T = 1 / 0\nprint(T.__name__)"),
 ("m9_alias_cached", "type V = [1,2]\nprint(V.__value__ is V.__value__)"),
 ("m9_alias_params", "type V = int\nprint(V.__type_params__)"),
 ("m9_alias_exception", "type T = 1 / 0\ntry:\n    print(T.__value__)\nexcept ZeroDivisionError:\n    print('caught')"),
 ("m9_lazy_import_alias", "lazy import math as m\nprint(m.sqrt(9))"),
 ("m9_lazy_import_deferred", "lazy import imaginary_missing_module_983\nprint('not_loaded')"),
 ("m9_lazy_import_callable", "lazy import math\ns=math.sqrt\nprint(s(25))"),
 ("m9_lazy_import_type", "lazy import math\nprint(type(math).__name__)"),
]
ids={v["id"] for v in manifest}
for name,code in sources:
    if name not in ids:
        manifest.append({"id":name,"category":"python_315","mode":"positive","source":code,"grammar_rules":["type_alias","lazy_import"]})
path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Added",len(sources),"type alias/lazy-import differential fixtures")
