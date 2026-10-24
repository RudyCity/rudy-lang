#!/usr/bin/env python3
"""gen.py - deterministic differential-program generator (Grand Plan P1-5).

One seeded AST -> two renderings (.rdy and .py) with IDENTICAL semantics,
so run.py can compare Rudy against CPython on random programs.

Feature set = exactly the constructs proven identical by
fuzz/differential/probes/*.rdy (rudy 7.256.1 vs CPython 3.12.7).
Known divergences are deliberately avoided here and reported separately:
  D1  '%' with possibly-negative operand   (Rudy is C-style; Python divisor-sign)
  D2  'int * str'                          (Rudy supports only 'str * int')
  D3  printing dicts                       (Rudy hash order, Python insertion)
  D4  '**' / int64 overflow                (Rudy int64-only, overflows to 0)
  D5  string relational comparison         (Rudy: TypeError)
  D6  range(negative step)                 (Rudy iterates zero times)

Termination / validity guarantees (by construction):
  - while: guard var incremented FIRST; guard not assignable in body
  - for-in loops never mutate the iterated list
  - recursion: fixed templates only (fib k<=20 / countdown k<=20), never
    callable from random code
  - '*' only between literals/int vars with tracked magnitude <= 1000 and
    non-negative; every int var carries an upper-bound estimate (est) that
    is never allowed to shrink on reassignment -> all values <= ~4e9,
    products <= 1e6 per step: int64-safe
  - '%' only on provably non-negative left operand, literal divisor 1..9
  - '//' only with literal divisor 1..9 (floor semantics verified identical)
  - list literal index/pops bounded by tracked min-size; dict gets only on
    keys set before; string indexing only when tracked min length >= 5
  - if/elif/else branches merge env metadata worst-case (est=max, slen=min,
    pops+=extra) so no later statement can read an undeclared var

Selftest:  python3 gen.py --selftest 300
"""
import random

STRINGS = ["alphabravo", "differential", "rudyfuzz", "paritycheck",
           "stresstest"]
STR_MIN = 10                      # every emitted literal has len >= STR_MIN
DKEYS = ["alpha", "beta", "gamma", "delta", "omega"]


class Gen:
    def __init__(self, rng):
        self.r = rng
        self.n = 0
        # env: name -> dict(t=int|str|bool|list|dict|none, est, nn, et, size,
        #                   keys(set), pops, slen)
        self.env = {}
        self.funcs = {}            # name -> (arity, ndefaults, rettype)
        self.loop = 0
        self.stats = {}

    # ---------- bookkeeping ----------
    def fresh(self):
        self.n += 1
        return "v%d" % self.n

    def note(self, feat):
        self.stats[feat] = self.stats.get(feat, 0) + 1

    def declare(self, name, **kw):
        base = {"t": "int", "est": 40, "nn": False, "et": None, "size": 0,
                "keys": set(), "pops": 0, "slen": 0}
        base.update(kw)
        self.env[name] = base
        return name

    def names(self, t=None):
        return [k for k, v in self.env.items() if t is None or v["t"] == t]

    # ---------- int expressions (node = (kind, ..., nonneg_flag)) ----------
    def e_int(self, d=0):
        pool = ["lit", "lit", "var", "len"]
        if d < 3:
            pool += ["bin", "bin", "neg", "idx", "dget", "tern", "ibool"]
            if self.funcs:
                pool.append("callf")
        if d < 2 and self.loop == 0:
            pool.append("mul")
        k = self.r.choice(pool)
        if k == "lit":
            self.note("int_lit")
            return ("num", self.r.randint(0, 40), True)
        if k == "var":
            vs = self.names("int")
            if not vs:
                return ("num", self.r.randint(0, 40), True)
            name = self.r.choice(vs)
            return ("var", name, self.env[name]["nn"])
        if k == "len":
            for t in ("list", "str", "dict"):
                vs = self.names(t)
                if vs:
                    self.note("len_" + t)
                    return ("len", ("var", self.r.choice(vs)), True)
            return ("num", self.r.randint(0, 40), True)
        if k == "idx":
            vs = [v for v in self.names("list")
                  if self.env[v]["et"] == "int"
                  and self.env[v]["size"] - self.env[v]["pops"] > 0]
            if not vs:
                return ("num", self.r.randint(0, 40), True)
            v = self.r.choice(vs)
            avail = self.env[v]["size"] - self.env[v]["pops"]
            self.note("list_index")
            return ("index", ("var", v),
                    self.r.randint(0, avail - 1), False)
        if k == "dget":
            vs = [v for v in self.names("dict") if self.env[v]["keys"]]
            if not vs:
                return ("num", self.r.randint(0, 40), True)
            v = self.r.choice(vs)
            key = self.r.choice(sorted(self.env[v]["keys"]))
            self.note("dict_get")
            return ("dget", ("var", v), key, False)
        if k == "ibool":
            return ("ibool", self.e_bool(d + 1), True)
        if k == "callf":
            cands = [f for f, a in self.funcs.items() if a[2] == "int"]
            if not cands:
                return ("num", self.r.randint(0, 40), True)
            name = self.r.choice(cands)
            arity, ndef, _ = self.funcs[name]
            args = [self.e_int(d + 1) for _ in range(arity - ndef)]
            self.note("call_expr")
            return ("call", name, args, False)
        if k == "neg":
            e = self.e_int(d + 1)
            self.note("unary_minus")
            return ("neg", e, False)
        if k == "mul":
            return self.e_mul()
        if k == "tern":
            a = self.e_int(d + 1)
            b = self.e_int(d + 1)
            return ("tern", self.e_bool(d + 1), a, b, a[-1] and b[-1])
        op = self.r.choice(["+", "+", "-", "%", "//"])
        a = self.e_int(d + 1)
        if op == "%":
            if not a[-1]:
                a = ("num", self.r.randint(0, 40), True)
            self.note("mod")
            return ("bin", "%", a, ("num", self.r.randint(1, 9), True), True)
        if op == "//":
            self.note("floordiv")
            return ("bin", "//", a, ("num", self.r.randint(1, 9), True), False)
        if op == "+":
            b = self.e_int(d + 1)
            return ("bin", "+", a, b, a[-1] and b[-1])
        return ("bin", "-", a, self.e_int(d + 1), False)

    def e_mul(self):
        vs = [v for v in self.names("int")
              if self.env[v]["est"] <= 1000 and self.env[v]["nn"]]
        a = ("num", self.r.randint(0, 40), True)
        b = ("num", self.r.randint(0, 40), True)
        if vs and self.r.random() < 0.6:
            a = ("var", self.r.choice(vs), True)
            if vs and self.r.random() < 0.4:
                b = ("var", self.r.choice(vs), True)
        if max(1, self._est(a)) * max(1, self._est(b)) > 10 ** 9:
            b = ("num", 1, True)
        self.note("mul")
        return ("bin", "*", a, b, a[-1] and b[-1])

    def _est(self, e):
        if e[0] == "num":
            return max(1, e[1])
        if e[0] == "var":
            return max(1, self.env[e[1]]["est"])
        if e[0] in ("len", "ibool"):
            return 200
        return 10 ** 9

    # ---------- string expressions (node = (kind, ..., min_len)) ----------
    def e_str(self, d=0):
        pool = ["lit", "lit", "var"]
        if d < 3:
            pool += ["concat", "upper", "lower", "replace", "smul",
                     "sindex", "stoi"]
        k = self.r.choice(pool)
        if k == "lit":
            return ("strlit", self.r.choice(STRINGS), STR_MIN)
        if k == "var":
            vs = self.names("str")
            if not vs:
                return ("strlit", self.r.choice(STRINGS), STR_MIN)
            v = self.r.choice(vs)
            return ("svar", v, self.env[v]["slen"])
        if k == "concat":
            a = self.e_str(d + 1)
            b = self.e_str(d + 1)
            return ("splus", a, b, a[-1] + b[-1])
        if k in ("upper", "lower"):
            e = self.e_str(d + 1)
            self.note(k)
            return ("supper" if k == "upper" else "slower", e, e[-1])
        if k == "replace":
            e = self.e_str(d + 1)
            self.note("sreplace")
            return ("sreplace", e, self.r.choice("abcdefghij"),
                    self.r.choice("xyzw"), e[-1])
        if k == "smul":
            e = self.e_str(d + 1)
            n = self.r.randint(1, 3)
            self.note("str_mul")
            return ("smul", e, n, e[-1] * n)
        if k == "sindex":
            e = self.e_str(d + 1)
            if e[-1] >= 5 and self.r.random() < 0.7:
                self.note("str_index")
                return ("sindex", e, self.r.randint(0, 4), 1)
            return e
        if k == "stoi":
            self.note("str_of_int")
            return ("stoi", self.e_int(d + 1), 1)
        return ("strlit", self.r.choice(STRINGS), STR_MIN)

    # ---------- bool expressions ----------
    def e_bool(self, d=0):
        pool = ["cmp", "andor", "notb", "inlist", "instr", "bvar", "chain"]
        k = self.r.choice(pool)
        if k == "cmp":
            self.note("cmp")
            return ("cmp", self.r.choice(["<", "<=", ">", ">=", "==", "!="]),
                    self.e_int(d + 1), self.e_int(d + 1))
        if k == "andor" and d < 2:
            return ("bop", self.r.choice(["and", "or"]), self.e_bool(d + 1),
                    self.e_bool(d + 1))
        if k == "notb" and d < 2:
            return ("not", self.e_bool(d + 1))
        if k == "inlist":
            vs = [v for v in self.names("list") if self.env[v]["et"] == "int"]
            if vs:
                self.note("in_list")
                return ("inlist", self.e_int(d + 1), self.r.choice(vs))
            return ("cmp", "==", self.e_int(d + 1), self.e_int(d + 1))
        if k == "instr":
            vs = self.names("str")
            if vs:
                self.note("in_str")
                return ("instr", self.r.choice(["ell", "zz", "ra", "qu",
                                                "tv"]),
                        self.r.choice(vs))
            return ("cmp", "==", self.e_int(d + 1), self.e_int(d + 1))
        if k == "bvar":
            vs = self.names("bool")
            if vs:
                return ("bvar", self.r.choice(vs))
            return ("cmp", "==", self.e_int(d + 1), self.e_int(d + 1))
        if k == "chain" and d < 2:
            m = self.r.randint(2, 3)
            es = [self.e_int(d + 1) for _ in range(m)]
            ops = [self.r.choice(["<", "<=", ">", ">="])
                   for _ in range(m - 1)]
            self.note("chain_cmp")
            return ("chain", ops, es)
        return ("cmp", "==", self.e_int(d + 1), self.e_int(d + 1))

    # ---------- statements ----------
    def s_assign(self):
        r = self.r.random()
        if r < 0.42:
            ne = self.e_int()              # expr first: no self-reference
            name = self.declare(self.fresh(), t="int")
            return ("assign", name, ne)
        if r < 0.62:
            ne = self.e_str()
            name = self.declare(self.fresh(), t="str", slen=ne[-1])
            return ("sassign", name, ne)
        if r < 0.70:
            ne = self.e_bool()
            name = self.declare(self.fresh(), t="bool")
            return ("bassign", name, ne)
        if r < 0.86:
            et = "int" if self.r.random() < 0.75 else "str"
            k = 0 if self.r.random() < 0.25 else self.r.randint(1, 4)
            init = [self.e_int() if et == "int" else self.e_str()
                    for _ in range(k)]
            name = self.declare(self.fresh(), t="list", et=et, size=k)
            return ("lassign", name, init, et)
        name = self.declare(self.fresh(), t="dict")
        sets = [("dassign", name)]
        for key in self.r.sample(DKEYS, self.r.randint(1, 3)):
            ne = self.e_int()              # before adding: no self-dget
            self.env[name]["keys"].add(key)
            sets.append(("dset", name, key, ne))
        return ("block", sets)

    def s_reassign(self, protected=frozenset()):
        cands = [v for v in self.names() if v not in protected]
        if not cands:
            return self.s_assign()
        v = self.r.choice(cands)
        e = self.env[v]
        if e["t"] == "int":
            ne = self.e_int()
            e["est"] = max(e["est"], self._est(ne))
            e["nn"] = e["nn"] and ne[-1]
            return ("assign", v, ne)
        if e["t"] == "str":
            ne = self.e_str()
            e["slen"] = min(e["slen"], ne[-1])
            return ("sassign", v, ne)
        if e["t"] == "bool":
            return ("bassign", v, self.e_bool())
        if e["t"] == "list":
            if self.r.random() < 0.5:
                self.note("append")
                el = self.e_int() if e["et"] == "int" else self.e_str()
                return ("append", v, el)
            return self.s_listop(v)
        if e["t"] == "dict" and self.r.random() < 0.8:
            newk = [k for k in DKEYS if k not in e["keys"]]
            if newk and self.r.random() < 0.4:
                key = self.r.choice(newk)
                ne = self.e_int()          # before adding: RHS can't dget it
                e["keys"].add(key)
                return ("dset", v, key, ne)
            key = self.r.choice(sorted(e["keys"]))
            return ("dset", v, key, self.e_int())
        ne = self.e_int()
        return ("assign", self.declare(self.fresh(), t="int"), ne)

    def s_listop(self, v):
        e = self.env[v]
        if e["et"] == "int" and e["size"] - e["pops"] > 0 \
                and self.r.random() < 0.4:
            self.note("sort")
            return ("sort", v)
        if self.r.random() < 0.4:
            self.note("reverse")
            return ("reverse", v)
        if e["pops"] < e["size"] and self.r.random() < 0.5:
            e["pops"] += 1
            self.note("pop")
            return ("popst", v)
        avail = e["size"] - e["pops"]
        if avail > 0 and e["et"] == "int":
            self.note("list_write")
            return ("lset", v, self.r.randint(0, avail - 1),
                    self.e_int())
        self.note("append")
        return ("append", v, self.e_int() if e["et"] == "int"
                else self.e_str())

    def s_augassign(self, protected=frozenset()):
        ints = [v for v in self.names("int")
                if v not in protected and self.env[v]["est"] <= 10 ** 6]
        strs = [v for v in self.names("str") if v not in protected]
        lsts = [v for v in self.names("list") if v not in protected]
        r = self.r.random()
        if r < 0.5 and ints:
            v = self.r.choice(ints)
            ne = self.e_int()
            self.env[v]["est"] += self._est(ne)
            self.env[v]["nn"] = self.env[v]["nn"] and ne[-1]
            self.note("aug_int")
            return ("aug", v, "+", ne)
        if r < 0.8 and strs:
            v = self.r.choice(strs)
            add = self.e_str()
            self.env[v]["slen"] += add[-1]
            self.note("aug_str")
            return ("saug", v, add)
        if lsts:
            v = self.r.choice(lsts)
            e = self.env[v]
            el = self.e_int() if e["et"] == "int" else self.e_str()
            self.note("aug_list")
            return ("laug", v, el)
        ne = self.e_int()
        return ("assign", self.declare(self.fresh(), t="int"), ne)

    def s_print(self):
        args = []
        for _ in range(self.r.randint(1, 3)):
            t = self.r.choice(["int", "int", "str", "bool", "list"])
            if t == "int":
                args.append(("pint", self.e_int()))
            elif t == "str":
                args.append(("pstr", self.e_str()))
            elif t == "bool":
                args.append(("pbool", self.e_bool()))
            else:
                vs = self.names("list")
                if vs:
                    args.append(("plist", self.r.choice(vs)))
                else:
                    args.append(("pint", self.e_int()))
        self.note("print%d" % len(args))
        return ("print", args)

    def s_nonecheck(self):
        cands = [f for f, a in self.funcs.items() if a[2] == "none"]
        if not cands:
            return None
        name = self.r.choice(cands)
        arity, ndef, _ = self.funcs[name]
        args = [self.e_int() for _ in range(arity - ndef)]
        v = self.declare(self.fresh(), t="none")
        self.note("none_check")
        return ("block", [
            ("assign", v, ("call", name, args, False)),
            ("print", [("pbool", ("cmp", "==", ("var", v, False),
                                 ("none",), False))]),
        ])

    def s_if(self, depth, protected=frozenset()):
        pre_env = dict(self.env)         # shared value dicts (metadata
        pre_keys = {k: set(v["keys"]) for k, v in self.env.items()
                    if v["t"] == "dict"}   # mutations persist across
        pre_slen = {k: v["slen"] for k, v in self.env.items()
                    if v["t"] == "str"}    # branches on purpose)
        pre_size = {k: v["size"] for k, v in self.env.items()
                    if v["t"] == "list"}
        branches = []
        for _ in range(1 + self.r.randint(0, 2)):
            cond = self.e_bool()
            branches.append((cond, self.body(depth + 1,
                                             protected=protected)))
            # drop THIS branch's declarations AND its dict-key additions
            # before generating the next: at most one branch executes
            self.env = dict(pre_env)
            for k, ks in pre_keys.items():
                self.env[k]["keys"] = set(ks)  # fresh copy: never alias the snapshot
        self.env = dict(pre_env)
        for k, ks in pre_keys.items():
            self.env[k]["keys"] = set(ks)  # fresh copy: never alias the snapshot
        els = self.body(depth + 1, protected=protected) if \
            self.r.random() < 0.6 else []
        self.env = dict(pre_env)
        # restore get-safe/index-safe/len-safe bounds (conservative)
        for k, ks in pre_keys.items():
            self.env[k]["keys"] = set(ks)  # fresh copy: never alias the snapshot
        for k, s in pre_slen.items():
            self.env[k]["slen"] = min(s, self.env[k]["slen"])
        for k, s in pre_size.items():
            self.env[k]["size"] = s
        return ("if", branches, els)

    def s_while(self, depth, protected=frozenset()):
        g = self.declare(self.fresh(), t="int", nn=True, est=40)
        limit = self.r.randint(2, 12)
        step = self.r.randint(1, 2)
        prot2 = frozenset(protected | set(self.env) | {g})
        pre_keys = {k: set(v["keys"]) for k, v in self.env.items()
                    if v["t"] == "dict"}
        self.loop += 1
        body = [("assign", g, ("bin", "+", ("var", g, True),
                               ("num", step, True), True))]
        body += self.body(depth + 1, n=self.r.randint(1, 4),
                          protected=prot2)
        self.loop -= 1
        # keep pre-loop vars + guard (with live-updated metadata);
        # drop loop-locals; dict keys restored: body dsets may be conditional
        self.env = {k: v for k, v in self.env.items() if k in prot2}
        for k, ks in pre_keys.items():
            self.env[k]["keys"] = set(ks)  # fresh copy: never alias the snapshot
        return ("block", [
            ("assign", g, ("num", 0, True)),
            ("while", g, limit, body),
        ])

    def s_for(self, depth, protected=frozenset()):
        v = self.fresh()
        lv = None
        if self.r.random() >= 0.55 and self.names("list"):
            lv = self.r.choice(self.names("list"))
        a = self.r.randint(0, 5)
        b = a + self.r.randint(1, 8)
        self.loop += 1
        prot2 = frozenset(protected | set(self.env) | ({lv} if lv else set()))
        saved = self.env
        pre_keys = {k: set(v["keys"]) for k, v in saved.items()
                    if v["t"] == "dict"}
        self.env = {k: dict(val) for k, val in saved.items()}
        out = self.body(depth + 1, n=self.r.randint(1, 4),
                        protected=prot2)
        self.env = saved   # loop-local decls dropped; pre metadata kept
        for k, ks in pre_keys.items():   # undo shared-set pollution
            self.env[k]["keys"] = set(ks)  # fresh copy: never alias the snapshot
        self.loop -= 1
        if lv:
            self.note("for_list")
            return ("forlist", v, lv, out)
        which = self.r.randint(0, 2)
        if which == 0:
            self.note("for_range1")
            return ("forrange", v, (b,), out)
        if which == 1:
            self.note("for_range2")
            return ("forrange", v, (a, b), out)
        self.note("for_range3")
        return ("forrange", v, (a, b, self.r.randint(1, 3)), out)

    def body(self, depth, n=None, protected=frozenset()):
        if n is None:
            n = self.r.randint(1, 4)
        out = []
        for _ in range(n):
            pool = [lambda: self.s_reassign(protected),
                    self.s_assign, self.s_print,
                    lambda: self.s_augassign(protected)]
            if depth < 2:
                pool += [lambda: self.s_if(depth, protected),
                         lambda: self.s_while(depth, protected),
                         lambda: self.s_for(depth, protected)]
            if self.loop > 0:
                pool.append(lambda: self.r.choice([("break",),
                                                   ("continue",)]))
            if self.funcs and any(a[2] == "none" for a in self.funcs.values()):
                pool.append(self.s_nonecheck)
            st = self.r.choice(pool)()
            if st is not None:
                out.append(st)
        return out or [("print", [("pint", ("num", 1, True))])]

    # ---------- functions ----------
    def s_def(self):
        name = "fn%d" % (len(self.funcs) + 1)
        arity = self.r.randint(1, 3)
        ndef = self.r.randint(0, 1) if arity > 1 else 0
        args = [self.fresh() for _ in range(arity)]
        rtype = self.r.choice(["int", "int", "str", "none"])
        saved, saved_loop = self.env, self.loop
        self.env, self.loop = {}, 0
        for a in args:
            self.declare(a, t="int")
        body = self.body(0, n=self.r.randint(1, 3))
        if rtype == "int":
            body.append(("return", self.e_int()))
        elif rtype == "str":
            body.append(("sreturn", self.e_str()))
        else:
            body.append(("returnnone",))
        self.env, self.loop = saved, saved_loop
        self.funcs[name] = (arity, ndef, rtype)
        self.note("def_" + rtype)
        return ("def", name, args, ndef, body)

    def s_recursion(self):
        name = "rec%d" % (len(self.funcs) + 1)
        k = self.r.randint(4, 20) if self.r.random() < 0.5 else \
            self.r.randint(3, 20)
        if k % 2 == 0:
            self.note("rec_fib")
            return (("deft", name,
                     ["def %s(n):" % name, "    if n < 2:",
                      "        return n",
                      "    return %s(n - 1) + %s(n - 2)" % (name, name)]),
                    ("print", [("pint", ("call", name,
                                         [("num", k, True)], False))]))
        self.note("rec_countdown")
        return (("deft", name,
                 ["def %s(n):" % name, "    if n == 0:", "        return 0",
                  "    return n + %s(n - 1)" % name]),
                ("print", [("pint", ("call", name,
                                     [("num", k, True)], False))]))

    # ---------- program ----------
    def program(self):
        defs = []
        for _ in range(self.r.randint(0, 2)):
            defs.append(self.s_def())
        rec = self.s_recursion() if self.r.random() < 0.5 else None
        if rec:
            defs.append(rec[0])
            main_first = [rec[1]]
        else:
            main_first = []
        main = main_first + self.body(0, n=self.r.randint(6, 12))
        return {"defs": defs, "main": main, "stats": self.stats}


def generate_program(seed):
    return Gen(random.Random(seed)).program()


# ---------- renderer (all syntax verified identical by probes) ----------
def q(s):
    return '"%s"' % s


def render(prog):
    lines = []

    def emit(indent, s):
        lines.append("    " * indent + s)

    def ex(e):
        k = e[0]
        if k == "num":
            return str(e[1])
        if k == "var":
            return e[1]
        if k == "none":
            return "None"
        if k == "bin":
            return "(%s %s %s)" % (ex(e[2]), e[1], ex(e[3]))
        if k == "neg":
            return "-(%s)" % ex(e[1])
        if k == "len":
            return "len(%s)" % e[1][1]
        if k == "index":
            return "%s[%d]" % (e[1][1], e[2])
        if k == "dget":
            return "%s[%s]" % (e[1][1], q(e[2]))
        if k == "ibool":
            return "int(%s)" % ex(e[1])
        if k == "call":
            return "%s(%s)" % (e[1], ", ".join(ex(a) for a in e[2]))
        if k == "tern":
            return "(%s if %s else %s)" % (ex(e[2]), ex(e[1]), ex(e[3]))
        if k == "strlit":
            return q(e[1])
        if k == "svar":
            return e[1]
        if k == "splus":
            return "(%s + %s)" % (ex(e[1]), ex(e[2]))
        if k == "supper":
            return "%s.upper()" % ex(e[1])
        if k == "slower":
            return "%s.lower()" % ex(e[1])
        if k == "sreplace":
            return "%s.replace(%s, %s)" % (ex(e[1]), q(e[2]), q(e[3]))
        if k == "smul":
            return "(%s * %d)" % (ex(e[1]), e[2])
        if k == "sindex":
            return "%s[%d]" % (ex(e[1]), e[2])
        if k == "stoi":
            return "str(%s)" % ex(e[1])
        if k == "cmp":
            return "(%s %s %s)" % (ex(e[2]), e[1], ex(e[3]))
        if k == "bop":
            return "(%s %s %s)" % (ex(e[2]), e[1], ex(e[3]))
        if k == "not":
            return "(not %s)" % ex(e[1])
        if k == "inlist":
            return "(%s in %s)" % (ex(e[1]), e[2])
        if k == "instr":
            return "(%s in %s)" % (q(e[1]), e[2])
        if k == "bvar":
            return e[1]
        if k == "chain":
            parts = [ex(e[2][0])]
            for op, e2 in zip(e[1], e[2][1:]):
                parts.append(op)
                parts.append(ex(e2))
            return "(" + " ".join(parts) + ")"
        raise ValueError(k)

    def parg(a):
        if a[0] == "plist":
            return a[1]
        return ex(a[1])

    def stmt(st, ind):
        k = st[0]
        if k in ("assign", "sassign", "bassign"):
            emit(ind, "%s = %s" % (st[1], ex(st[2])))
        elif k == "lassign":
            emit(ind, "%s = [%s]" % (st[1], ", ".join(ex(x) for x in st[2])))
        elif k == "dassign":
            emit(ind, "%s = {}" % st[1])
        elif k == "block":
            for s2 in st[1]:
                stmt(s2, ind)
        elif k == "print":
            emit(ind, "print(%s)" % ", ".join(parg(a) for a in st[1]))
        elif k == "aug":
            emit(ind, "%s += %s" % (st[1], ex(st[3])))
        elif k == "saug":
            emit(ind, "%s += %s" % (st[1], ex(st[2])))
        elif k == "laug":
            emit(ind, "%s += [%s]" % (st[1], ex(st[2])))
        elif k == "append":
            emit(ind, "%s.append(%s)" % (st[1], ex(st[2])))
        elif k == "lset":
            emit(ind, "%s[%d] = %s" % (st[1], st[2], ex(st[3])))
        elif k == "dset":
            emit(ind, "%s[%s] = %s" % (st[1], q(st[2]), ex(st[3])))
        elif k == "sort":
            emit(ind, "%s.sort()" % st[1])
        elif k == "reverse":
            emit(ind, "%s.reverse()" % st[1])
        elif k == "popst":
            emit(ind, "%s.pop()" % st[1])
        elif k == "if":
            first = True
            for cond, body in st[1]:
                emit(ind, "%s %s:" % ("if" if first else "elif", ex(cond)))
                first = False
                for s2 in body:
                    stmt(s2, ind + 1)
            if st[2]:
                emit(ind, "else:")
                for s2 in st[2]:
                    stmt(s2, ind + 1)
        elif k == "while":
            emit(ind, "while %s < %d:" % (st[1], st[2]))
            for s2 in st[3]:
                stmt(s2, ind + 1)
        elif k == "forrange":
            emit(ind, "for %s in range(%s):" %
                 (st[1], ", ".join(str(x) for x in st[2])))
            for s2 in st[3]:
                stmt(s2, ind + 1)
        elif k == "forlist":
            emit(ind, "for %s in %s:" % (st[1], st[2]))
            for s2 in st[3]:
                stmt(s2, ind + 1)
        elif k in ("break", "continue"):
            emit(ind, k)
        elif k in ("return", "sreturn"):
            emit(ind, "return %s" % ex(st[1]))
        elif k == "returnnone":
            emit(ind, "return None")
        elif k == "def":
            _, name, args, ndef, body = st
            head = args[:len(args) - ndef]
            defaults = args[len(args) - ndef:]
            sig = head + ["%s=%d" % (a, i + 1)
                          for i, a in enumerate(defaults)]
            emit(ind, "def %s(%s):" % (name, ", ".join(sig)))
            for s2 in body:
                stmt(s2, ind + 1)
            emit(ind, "")
        elif k == "deft":
            for tpl in st[2]:
                emit(ind, tpl)
            emit(ind, "")
        else:
            raise ValueError(k)

    for d in prog["defs"]:
        stmt(d, 0)
    for s in prog["main"]:
        stmt(s, 0)
    return "\n".join(lines) + "\n"


def render_rudy(prog):
    return render(prog)


def render_python(prog):
    return render(prog)


# ---------- local selftest ----------
def _selftest(n):
    import subprocess
    import sys
    import tempfile
    import os
    ok = fail = 0
    fails = []
    for seed in range(1000, 1000 + n):
        prog = generate_program(seed)
        src = render_python(prog)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                         encoding="utf-8") as f:
            f.write(src)
            path = f.name
        try:
            r = subprocess.run([sys.executable, path], capture_output=True,
                               text=True, timeout=10)
            if r.returncode != 0:
                fail += 1
                tail = r.stderr.strip().splitlines()
                fails.append((seed, tail[-1][:140] if tail else "?"))
            else:
                ok += 1
        except subprocess.TimeoutExpired:
            fail += 1
            fails.append((seed, "TIMEOUT"))
        finally:
            os.unlink(path)
    print("selftest: %d ok, %d fail" % (ok, fail))
    for seed, err in fails[:10]:
        print("  seed %d: %s" % (seed, err))
    return 1 if fail else 0


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        sys.exit(_selftest(int(sys.argv[2])))
    if len(sys.argv) > 2 and sys.argv[1] == "--show":
        p = generate_program(int(sys.argv[2]))
        print(render_python(p))
    else:
        print(__doc__)
