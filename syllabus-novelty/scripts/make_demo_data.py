"""Generate a clearly-labelled DEMO corpus so the whole pipeline can run end-to-end.

!! DEMO ONLY !!  These syllabi are synthetic. Replace data/raw/syllabi/ with real syllabi
and build real labels with scripts/make_annotation_sheet.py before submitting.

Each synthetic course is assembled from a bank of topics, each with several wording variants,
so lexical overlap and semantic overlap differ. Ground-truth overlap = Jaccard of topic sets.
"""
import argparse, json, random, itertools, pathlib
import pandas as pd

BANK = {
"CSE": """Machine Learning/Statistical Learning|regression,classification,overfitting,gradient descent,cross validation,feature engineering,decision trees,neural networks
Database Systems/Data Management|relational model,SQL,normalization,transactions,indexing,query optimization,ER diagrams,concurrency control
Operating Systems/System Software|process scheduling,memory management,paging,deadlock,file systems,threads,synchronization,virtual memory
Computer Networks/Network Protocols|TCP,IP addressing,routing,congestion control,HTTP,DNS,OSI model,switching
Data Structures and Algorithms/Algorithm Design|sorting,trees,graphs,dynamic programming,hashing,complexity analysis,greedy methods,heaps
Software Engineering/Software Development Methods|requirements,UML,agile,testing,version control,design patterns,maintenance,project estimation
Compiler Design/Language Processors|lexical analysis,parsing,syntax trees,code generation,optimization passes,symbol tables,grammars,intermediate code
Information Security/Cyber Security|cryptography,authentication,firewalls,malware,access control,public key,intrusion detection,risk assessment
Computer Graphics/Visual Computing|rasterization,transformations,shading,ray tracing,textures,clipping,rendering pipeline,animation
Artificial Intelligence/Intelligent Systems|search strategies,knowledge representation,logic,planning,heuristics,agents,constraint satisfaction,reasoning
Natural Language Processing/Text Analytics|tokenization,embeddings,language models,parsing,sentiment,named entities,machine translation,corpora
Cloud Computing/Distributed Systems|virtualization,containers,microservices,load balancing,consensus,replication,scalability,serverless""",
"MAT": """Linear Algebra/Matrix Theory|vectors,eigenvalues,determinants,vector spaces,orthogonality,matrix decomposition,linear maps,rank
Calculus/Differential and Integral Calculus|limits,derivatives,integration,series,multivariable functions,partial derivatives,Taylor expansion,continuity
Probability Theory/Random Processes|random variables,distributions,expectation,conditional probability,central limit theorem,Markov chains,Bayes rule,moments
Statistics/Statistical Inference|hypothesis testing,confidence intervals,estimation,ANOVA,sampling,p values,regression analysis,nonparametric tests
Discrete Mathematics/Combinatorics|sets,relations,counting,recurrences,logic,induction,permutations,generating functions
Optimization/Operations Research|linear programming,simplex,duality,convexity,integer programming,network flows,Lagrange multipliers,sensitivity analysis
Numerical Methods/Scientific Computing|root finding,interpolation,numerical integration,error analysis,iterative solvers,finite differences,stability,least squares
Differential Equations/Dynamical Systems|ordinary differential equations,Laplace transform,stability,phase portraits,boundary value problems,Fourier series,partial differential equations,existence theorems
Graph Theory/Network Science|connectivity,coloring,matching,planar graphs,spanning trees,shortest paths,centrality,random graphs
Real Analysis/Mathematical Analysis|sequences,metric spaces,compactness,uniform convergence,measure,Riemann integral,completeness,continuity proofs
Abstract Algebra/Algebraic Structures|groups,rings,fields,homomorphisms,subgroups,polynomials,Galois theory,modules
Number Theory/Cryptographic Mathematics|primes,congruences,modular arithmetic,Diophantine equations,quadratic residues,RSA,factorization,Euler function""",
"ECE": """Digital Logic Design/Digital Electronics|Boolean algebra,combinational circuits,flip flops,counters,Karnaugh maps,multiplexers,state machines,registers
Signals and Systems/Signal Analysis|convolution,Fourier transform,sampling,Z transform,LTI systems,frequency response,filters,Laplace analysis
Analog Circuits/Electronic Devices|diodes,transistors,amplifiers,biasing,feedback,operational amplifiers,oscillators,frequency response of amplifiers
Embedded Systems/Microcontroller Programming|microcontrollers,interrupts,timers,GPIO,serial communication,RTOS,firmware,sensor interfacing
Communication Systems/Analog and Digital Communication|modulation,AM FM,noise,bandwidth,multiplexing,PCM,channel capacity,error coding
VLSI Design/Integrated Circuits|CMOS,fabrication,layout,timing analysis,power dissipation,standard cells,Verilog,synthesis
Control Systems/Feedback Control|transfer functions,stability criteria,root locus,PID controllers,Bode plots,state space,compensators,steady state error
Digital Signal Processing/DSP Algorithms|FFT,FIR filters,IIR filters,windowing,multirate processing,spectral analysis,quantization,adaptive filters
Electromagnetic Theory/Fields and Waves|Maxwell equations,wave propagation,transmission lines,antennas,waveguides,polarization,Poynting vector,boundary conditions
Wireless Networks/Mobile Communication|cellular systems,fading,MIMO,handoff,OFDM,spectrum allocation,5G,propagation models
Power Electronics/Energy Conversion|rectifiers,inverters,converters,thyristors,PWM,motor drives,power quality,harmonics
Internet of Things/Sensor Networks|sensors,gateways,MQTT,low power protocols,edge computing,telemetry,LoRa,smart devices""",
"MGT": """Marketing Management/Consumer Marketing|segmentation,positioning,branding,pricing strategy,advertising,consumer behavior,market research,distribution channels
Corporate Finance/Financial Management|capital budgeting,cost of capital,valuation,dividend policy,leverage,working capital,risk and return,financial markets
Human Resource Management/Organizational Behavior|recruitment,performance appraisal,motivation,leadership,training,compensation,team dynamics,organizational culture
Operations Management/Production Systems|process design,inventory control,quality management,scheduling,lean manufacturing,capacity planning,forecasting,six sigma
Strategic Management/Business Strategy|competitive advantage,SWOT,corporate strategy,value chain,mergers,strategic planning,industry analysis,innovation strategy
Financial Accounting/Accounting Principles|journal entries,balance sheet,income statement,cash flow,depreciation,ledgers,auditing basics,ratio analysis
Entrepreneurship/Venture Creation|business models,startup funding,lean canvas,pitching,market validation,venture capital,scaling,founder skills
Supply Chain Management/Logistics|procurement,warehousing,transportation,demand planning,vendor selection,distribution networks,bullwhip effect,reverse logistics
Business Analytics/Data Driven Decisions|dashboards,descriptive analytics,forecasting,data visualization,A/B testing,KPIs,customer analytics,predictive modeling
Business Law/Corporate Governance|contracts,company law,intellectual property,regulation,ethics,compliance,arbitration,shareholder rights
International Business/Global Trade|exchange rates,trade policy,tariffs,cross border strategy,export import,globalization,cultural differences,foreign investment
Project Management/Program Delivery|scheduling,risk management,work breakdown structure,critical path,stakeholders,budgeting,agile delivery,resource allocation""",
}
TOPICS = {}
for dept, blob in BANK.items():
    for i, line in enumerate(blob.strip().splitlines()):
        titles, kws = line.split("|")
        TOPICS[f"{dept}{i:02d}"] = dict(dept=dept, titles=titles.split("/"), kws=kws.split(","))

GENERIC = ["Case studies and practical exercises reinforce the theory.",
           "Guest lectures from industry practitioners are arranged.",
           "Students maintain a reflective learning journal.",
           "Tutorial sessions focus on problem solving."]
AUTHORS = ["Anderson", "Banerjee", "Chen", "Dasgupta", "Evans", "Fischer", "Gupta", "Hoffman", "Iyer", "Jensen"]
LEVEL = ["Introduction to", "Fundamentals of", "Applied", "Advanced", "Principles of"]
OBJ = ["To build a working understanding of {t}, including {a} and {b}.",
       "To enable learners to analyse problems involving {a}, {b} and {c}.",
       "To provide exposure to {t} with emphasis on {a}."]
OUT = ["Apply {a} and {b} to solve representative problems in {t}.",
       "Evaluate the role of {c} within {t}.",
       "Design small solutions that combine {a}, {b} and {c}."]


def render(cid, topic_ids, rng):
    ts = [TOPICS[t] for t in topic_ids]
    first = rng.choice(ts)
    title = f"{rng.choice(LEVEL)} {rng.choice(first['titles'])}"
    lines = [f"Course Title: {title}", f"Course Code: {cid}", "", "Prerequisites:"]
    pre = rng.sample(list(TOPICS.values()), 2)
    lines += [f"- {rng.choice(p['titles'])}" for p in pre]
    lines += ["", "Objectives:"]
    for t in rng.sample(ts, min(3, len(ts))):
        a, b, c = rng.sample(t["kws"], 3)
        lines.append("- " + rng.choice(OBJ).format(t=rng.choice(t["titles"]).lower(), a=a, b=b, c=c))
    lines += ["", "Learning Outcomes:"]
    for t in rng.sample(ts, min(3, len(ts))):
        a, b, c = rng.sample(t["kws"], 3)
        lines.append("- " + rng.choice(OUT).format(t=rng.choice(t["titles"]).lower(), a=a, b=b, c=c))
    lines += ["", "Syllabus:"]
    for i, t in enumerate(ts, 1):
        ks = rng.sample(t["kws"], 5)
        lines.append(f"Unit {i}: {rng.choice(t['titles'])}")
        lines.append(f"Covers {ks[0]}, {ks[1]} and {ks[2]}; further study of {ks[3]} and {ks[4]}. {rng.choice(GENERIC)}")
    lines += ["", "Textbooks:"]
    for tid in rng.sample(topic_ids, min(3, len(topic_ids))):
        t = TOPICS[tid]
        lines.append(f"- {AUTHORS[hash(tid) % 10]} (2018). {t['titles'][0]}: Theory and Practice.")
    lines += ["", "Assessment:", "Continuous assessment 30%, mid-term 20%, end-term 50%."]
    return "\n".join(lines), title


def main(a):
    rng = random.Random(a.seed)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.txt"):
        f.unlink()
    depts = list(BANK)
    course_topics = {}
    for d in depts:
        for k in range(a.per_dept):
            pool = [t for t in TOPICS if t.startswith(d)]
            n = rng.choice([5, 5, 6])
            tids = rng.sample(pool, n)
            if rng.random() < 0.15:                       # interdisciplinary course
                other = rng.choice([t for t in TOPICS if not t.startswith(d)])
                tids[-1] = other
            course_topics[f"{d}{101 + k}"] = tids
    ids = list(course_topics)
    for k in range(a.clones):                              # near-duplicate / derived courses
        parent = rng.choice(ids)
        tids = list(course_topics[parent])
        for _ in range(rng.choice([0, 1, 1, 2])):
            tids[rng.randrange(len(tids))] = rng.choice(list(TOPICS))
        tids = list(dict.fromkeys(tids))
        d = parent[:3]
        course_topics[f"{d}{301 + k}"] = tids
    titles = {}
    for cid, tids in course_topics.items():
        text, title = render(cid, tids, rng)
        (out / f"{cid}.txt").write_text(text, encoding="utf8")
        titles[cid] = title
    # --- pair sampling (stratified over true overlap) ---
    allp = []
    for x, y in itertools.combinations(course_topics, 2):
        sx, sy = set(course_topics[x]), set(course_topics[y])
        j = len(sx & sy) / len(sx | sy)
        allp.append((x, y, j))
    cls = lambda j: "Low" if j < 0.2 else ("Medium" if j < 0.5 else "High")
    by = {"Low": [], "Medium": [], "High": []}
    for p in allp:
        by[cls(p[2])].append(p)
    pairs = []
    quota = {"Low": a.pairs // 3, "Medium": a.pairs // 3, "High": a.pairs // 3}
    for c, lst in by.items():
        rng.shuffle(lst)
        pairs += lst[: quota[c]]
    rows = []
    order = ["Low", "Medium", "High"]
    for x, y, j in pairs:
        lab = cls(j)
        if rng.random() < a.label_noise:                   # simulate annotator disagreement
            i = order.index(lab)
            lab = order[max(0, min(2, i + rng.choice([-1, 1])))]
        rows.append(dict(a_id=x, b_id=y, label=lab, similarity=round(j, 3), label_source="demo_synthetic"))
    pd.DataFrame(rows).to_csv("data/processed/pairs.csv", index=False)
    json.dump({"topics": course_topics}, open("data/raw/_demo_truth.json", "w"))
    print(f"courses={len(course_topics)} pairs={len(rows)} class counts:",
          {c: sum(r['label'] == c for r in rows) for c in order})
    print("available per class:", {c: len(l) for c, l in by.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/syllabi")
    ap.add_argument("--per-dept", type=int, default=30)
    ap.add_argument("--clones", type=int, default=40)
    ap.add_argument("--pairs", type=int, default=4500)
    ap.add_argument("--label-noise", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
