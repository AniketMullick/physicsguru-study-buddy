import os
import datetime
from typing import TypedDict, List
from dotenv import load_dotenv

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ── State ──────────────────────────────────────────────────────────────────────
class CapstoneState(TypedDict):
    # Input
    question:       str           # user's current question

    # Memory
    messages:       List[dict]    # conversation history (sliding window)

    # Routing
    route:          str           # "retrieve", "memory_only", "tool"

    # RAG
    retrieved:      str           # ChromaDB context chunks
    sources:        List[str]     # source topic names

    # Tool
    tool_result:    str           # output from tool call (datetime or web search)

    # Answer
    answer:         str           # final LLM response

    # Quality control
    faithfulness:   float         # eval score 0.0–1.0
    eval_retries:   int           # safety valve counter

    # Domain-specific
    user_name:      str           # extracted from conversation if shared


# ── Knowledge Base ─────────────────────────────────────────────────────────────
DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "Units and Dimensions",
        "text": """Units and dimensions form the foundation of all physical measurements in engineering physics.
The SI system defines seven base quantities: length (metre, m), mass (kilogram, kg), time (second, s),
electric current (ampere, A), thermodynamic temperature (kelvin, K), amount of substance (mole, mol),
and luminous intensity (candela, cd). All other physical quantities are derived from these.

Dimensional analysis is a powerful technique used to check the correctness of physical equations,
derive relationships between physical quantities, and convert units from one system to another.
Every term in a physically valid equation must have the same dimensions — this is called dimensional homogeneity.

For example, the dimension of velocity is [LT⁻¹], acceleration is [LT⁻²], and force is [MLT⁻²].
If an equation has force on the left side, every term on the right must also reduce to [MLT⁻²].

Common dimensionless quantities include strain, refractive index, and relative permittivity.
The principle of homogeneity cannot determine dimensionless constants or distinguish between
physically different equations that happen to have the same dimensions."""
    },
    {
        "id": "doc_002",
        "topic": "Newton's Laws of Motion and Applications",
        "text": """Newton's three laws of motion govern the dynamics of all macroscopic objects in classical mechanics.

First Law (Law of Inertia): A body remains at rest or in uniform motion in a straight line unless acted
upon by an external net force. Inertia is the resistance of a body to changes in its state of motion.
Mass is the measure of inertia.

Second Law: The rate of change of linear momentum of a body is directly proportional to the applied
net force, and the change occurs in the direction of the force. Mathematically: F = ma, where F is
the net force in newtons, m is mass in kilograms, and a is acceleration in m/s².

Third Law: For every action, there is an equal and opposite reaction. Forces always occur in pairs
acting on two different bodies — never on the same body.

Key applications include:
- Calculating tension in strings and normal forces on inclined planes
- Analysing pulley systems (Atwood's machine)
- Friction problems: static friction (f ≤ μₛN) and kinetic friction (f = μₖN)
- Banking of roads: tan θ = v²/rg for a vehicle to navigate a curve safely

Impulse (J = F·Δt = Δp) explains why airbags and cushions reduce injury by extending the time
of force application, thereby reducing the peak force experienced."""
    },
    {
        "id": "doc_003",
        "topic": "Work, Energy and Power",
        "text": """Work is defined as the dot product of force and displacement: W = F·d·cos θ, where θ is the
angle between the force vector and displacement vector. Work is a scalar quantity measured in joules (J).
No work is done when force is perpendicular to displacement (e.g., centripetal force on circular motion).

The Work-Energy Theorem states that the net work done on a body equals the change in its kinetic energy:
W_net = ΔKE = ½mv² − ½mu²

Types of energy relevant to B.Tech Physics:
- Kinetic Energy: KE = ½mv²
- Potential Energy (gravitational): PE = mgh
- Elastic Potential Energy: PE = ½kx² (for springs following Hooke's Law)

Conservation of Mechanical Energy: In the absence of non-conservative forces (like friction),
the total mechanical energy (KE + PE) of a system remains constant.

Power is the rate of doing work: P = W/t = F·v, measured in watts (W).
1 horsepower = 746 watts.

Efficiency η = (useful output energy / total input energy) × 100%.

The concept of conservative and non-conservative forces is critical:
conservative forces (gravity, spring) have path-independent work and associated potential energy;
non-conservative forces (friction, air drag) dissipate energy as heat."""
    },
    {
        "id": "doc_004",
        "topic": "Oscillations and Simple Harmonic Motion",
        "text": """Simple Harmonic Motion (SHM) is a type of periodic motion where the restoring force is
directly proportional to the displacement from the mean position and acts opposite to it:
F = −kx, leading to a = −ω²x.

Key equations of SHM:
- Displacement: x(t) = A sin(ωt + φ)
- Velocity:     v(t) = Aω cos(ωt + φ)
- Acceleration: a(t) = −Aω² sin(ωt + φ)
- Angular frequency: ω = 2πf = 2π/T
- Time period of simple pendulum: T = 2π√(L/g)
- Time period of spring-mass system: T = 2π√(m/k)

Energy in SHM:
- KE = ½mω²(A² − x²) → maximum at mean position
- PE = ½mω²x²         → maximum at extreme positions
- Total energy = ½mω²A² = constant (independent of position)

Damped oscillations occur when a resistive force reduces amplitude over time.
Resonance occurs when the driving frequency equals the natural frequency of a system,
causing maximum amplitude. This is important in engineering for avoiding structural failures
(e.g., Tacoma Narrows Bridge collapse was partly due to resonance).

Free oscillations, forced oscillations, and resonance are all key exam topics."""
    },
    {
        "id": "doc_005",
        "topic": "Wave Optics: Interference and Diffraction",
        "text": """Wave optics explains phenomena that geometrical optics cannot, including interference,
diffraction, and polarisation.

Interference: When two coherent light waves superpose, they produce alternating bright (constructive)
and dark (destructive) fringes.
- Constructive interference: path difference = nλ (n = 0, 1, 2, ...)
- Destructive interference: path difference = (2n−1)λ/2

Young's Double Slit Experiment (YDSE):
- Fringe width: β = λD/d
  where λ = wavelength, D = distance from slits to screen, d = slit separation
- Condition for central bright fringe: path difference = 0

Diffraction: Bending of light around the edges of an obstacle or through a narrow slit.
Single slit diffraction: first minimum at sin θ = λ/a, where a is slit width.
The central maximum is twice as wide as secondary maxima.

Diffraction grating: d sin θ = nλ, where d is grating spacing, n is order of maximum.

Polarisation: Light is a transverse wave; polarisation restricts vibrations to one plane.
Malus's Law: I = I₀ cos²θ, where θ is the angle between polariser and analyser axes.
Brewster's angle: tan θ_B = n (refractive index), at which reflected light is fully polarised."""
    },
    {
        "id": "doc_006",
        "topic": "Electrostatics and Gauss's Law",
        "text": """Electrostatics deals with electric charges at rest and the forces, fields, and potentials they produce.

Coulomb's Law: The electrostatic force between two point charges q₁ and q₂ separated by distance r is:
F = kq₁q₂/r² = q₁q₂/(4πε₀r²)
where k = 9×10⁹ N·m²/C² and ε₀ = 8.85×10⁻¹² C²/(N·m²)

Electric field E = F/q₀ (force per unit test charge); E due to a point charge = kq/r²

Electric potential V = kq/r; potential difference ΔV = W/q (work done per unit charge)
Relation: E = −dV/dr (field is the negative gradient of potential)

Gauss's Law: The total electric flux through any closed surface equals the enclosed charge divided by ε₀:
Φ = ∮ E·dA = Q_enc/ε₀

Applications of Gauss's Law:
- Electric field due to infinite line charge: E = λ/(2πε₀r)
- Electric field due to infinite plane sheet: E = σ/(2ε₀)
- Electric field inside a conductor: E = 0
- Electric field outside a spherical shell: E = kQ/r²

Capacitance C = Q/V; for a parallel plate capacitor: C = ε₀A/d
Energy stored in capacitor: U = ½CV² = Q²/2C = QV/2"""
    },
    {
        "id": "doc_007",
        "topic": "Current Electricity and Circuits",
        "text": """Electric current I = dQ/dt is the rate of flow of charge, measured in amperes (A).
Current density J = I/A = nev_d, where n is charge carrier density, e is electron charge,
and v_d is drift velocity.

Ohm's Law: V = IR (valid for ohmic conductors at constant temperature)
Resistance R = ρL/A, where ρ is resistivity, L is length, A is cross-sectional area.
Resistivity increases with temperature for metals: ρ = ρ₀(1 + αΔT)

Kirchhoff's Laws:
- KCL (Junction Rule): Sum of currents entering a junction = sum leaving (charge conservation)
- KVL (Loop Rule): Sum of all potential differences around a closed loop = 0 (energy conservation)

Series and Parallel combinations:
- Series: R_eq = R₁ + R₂ + ... (same current, voltages add)
- Parallel: 1/R_eq = 1/R₁ + 1/R₂ + ... (same voltage, currents add)

Power dissipated: P = IV = I²R = V²/R

Wheatstone Bridge: Used to measure unknown resistance precisely.
Balanced condition: R₁/R₂ = R₃/R₄ (no current through galvanometer)

EMF (ε) is the work done per unit charge by a source. Terminal voltage: V = ε − Ir,
where r is internal resistance. Maximum power transfer occurs when external resistance = internal resistance."""
    },
    {
        "id": "doc_008",
        "topic": "Magnetic Effects of Current and Electromagnetic Induction",
        "text": """A current-carrying conductor produces a magnetic field around it (Oersted's discovery).

Biot-Savart Law: dB = (μ₀/4π)(I dl × r̂)/r²
Magnetic field at centre of circular loop: B = μ₀I/2R
Ampere's Law: ∮ B·dl = μ₀I_enc (analogous to Gauss's Law for magnetism)

Solenoid: B = μ₀nI inside (uniform), ≈ 0 outside; n = turns per unit length
Toroid: B = μ₀NI/(2πr) inside the core

Force on a current-carrying conductor in a magnetic field: F = BIL sin θ
Force between two parallel wires carrying currents I₁ and I₂ separated by d:
F/L = μ₀I₁I₂/(2πd) — attractive for same direction, repulsive for opposite.

Electromagnetic Induction (Faraday's Laws):
- Induced EMF: ε = −dΦ/dt (Φ = magnetic flux = B·A·cos θ)
- Lenz's Law: Induced current opposes the change causing it (by conservation of energy)

Motional EMF: ε = BLv (a conductor of length L moving at velocity v in field B)

Self-inductance: ε = −L(dI/dt); energy stored: U = ½LI²
Mutual inductance: ε₂ = −M(dI₁/dt)

AC circuits: X_L = ωL (inductive reactance), X_C = 1/ωC (capacitive reactance)
Impedance in LCR: Z = √(R² + (X_L − X_C)²)
Resonance frequency: f₀ = 1/(2π√LC)"""
    },
    {
        "id": "doc_009",
        "topic": "Modern Physics: Quantum Mechanics and Photoelectric Effect",
        "text": """Modern physics addresses phenomena that classical physics cannot explain, particularly at
atomic and subatomic scales.

Photoelectric Effect (Einstein, 1905):
Light consists of photons with energy E = hf = hc/λ, where h = 6.626×10⁻³⁴ J·s (Planck's constant).
When photons hit a metal surface, electrons are ejected if photon energy exceeds the work function (φ):
KE_max = hf − φ = eV_stop
The stopping potential V_stop is independent of intensity; the photoelectric current is
proportional to intensity. Threshold frequency: f₀ = φ/h.

de Broglie Hypothesis: Every moving particle has an associated wavelength:
λ = h/p = h/mv
This wave-particle duality was confirmed by electron diffraction experiments (Davisson-Germer).

Bohr's Model of the Hydrogen Atom:
- Electrons orbit the nucleus in stationary states (no radiation emitted)
- Quantisation of angular momentum: mvr = nħ (ħ = h/2π)
- Energy of nth level: Eₙ = −13.6/n² eV
- Radius of nth orbit: rₙ = 0.529n² Å (Bohr radius for n=1: a₀ = 0.529 Å)

Heisenberg's Uncertainty Principle: Δx·Δp ≥ ħ/2
(Position and momentum cannot both be known precisely simultaneously)

Nuclear Physics basics:
- Binding energy per nucleon measures nuclear stability
- Radioactive decay: N = N₀e^(−λt); half-life T½ = 0.693/λ
- Mass defect Δm is converted to energy: E = Δmc²"""
    },
    {
        "id": "doc_010",
        "topic": "Thermodynamics and Heat Transfer",
        "text": """Thermodynamics studies energy, heat, work, and their interconversions in physical systems.

Zeroth Law: If body A is in thermal equilibrium with B, and B with C, then A is in equilibrium with C.
This defines temperature as a fundamental quantity.

First Law (Energy Conservation): ΔU = Q − W
where ΔU = change in internal energy, Q = heat added to system, W = work done by system.
For an ideal gas: U depends only on temperature (U = nCᵥT for n moles).

Thermodynamic Processes:
- Isothermal (constant T): ΔU = 0, Q = W; PV = constant
- Adiabatic (Q = 0): PVᵞ = constant, γ = Cₚ/Cᵥ
- Isochoric (constant V): W = 0, ΔU = Q
- Isobaric (constant P): W = PΔV

Second Law: Heat cannot spontaneously flow from a cold body to a hot body.
Entropy (S) always increases in an irreversible process (ΔS ≥ 0 for isolated systems).

Carnot Engine (ideal heat engine):
- Efficiency: η = 1 − T_cold/T_hot (temperatures in Kelvin)
- No real engine can exceed Carnot efficiency

Heat Transfer mechanisms:
- Conduction: Q/t = kA(ΔT/Δx) — Fourier's Law; k = thermal conductivity
- Convection: natural (buoyancy-driven) and forced
- Radiation: P = εσAT⁴ (Stefan-Boltzmann Law); σ = 5.67×10⁻⁸ W/(m²K⁴)
  Newton's Law of Cooling: dT/dt = −k(T − T_ambient) for small temperature differences"""
    },
    {
        "id": "doc_011",
        "topic": "Lasers and Fiber Optics",
        "text": """Lasers (Light Amplification by Stimulated Emission of Radiation) are a key application of
modern physics studied in B.Tech Engineering Physics.

Interaction of radiation with matter:
- Stimulated Absorption: an atom absorbs a photon and moves to a higher energy level
- Spontaneous Emission: atom falls to lower level, emitting a photon randomly in any direction
- Stimulated Emission: an incident photon causes an excited atom to emit a photon of the same
  frequency, phase, and direction — this is the basis of laser action

Population Inversion: More atoms in the excited state than the ground state — essential for laser action.
Achieved by pumping (optical, electrical, or chemical).

Properties of laser light: Monochromatic (single wavelength), Coherent (fixed phase relationship),
Collimated (low divergence), High intensity.

Types of lasers: Ruby laser (solid state, 3-level), He-Ne laser (gas, 4-level, 632.8 nm),
Semiconductor laser (used in CD/DVD players and optical fibre communication).

Fiber Optics: Based on the principle of Total Internal Reflection (TIR).
TIR occurs when light travels from a denser to a rarer medium at an angle of incidence
greater than the critical angle: sin θ_c = n₂/n₁.

Numerical Aperture (NA) = √(n₁² − n₂²) — measures the light-gathering ability of the fibre.
Acceptance angle: θ_a = sin⁻¹(NA).

Types: Step-index (abrupt boundary), Graded-index (gradual change in refractive index, less dispersion).
Applications: Telecommunications, medical endoscopy, sensors."""
    },
    {
        "id": "doc_012",
        "topic": "Crystal Structure and X-Ray Diffraction",
        "text": """Solid-state physics and crystal structure are standard topics in B.Tech 1st year Engineering Physics.

A crystal is a periodic arrangement of atoms, ions, or molecules. The smallest repeating unit is
the unit cell. The three cubic unit cells commonly studied are:
- Simple Cubic (SC): 1 atom per unit cell; packing fraction = 52%
- Body-Centred Cubic (BCC): 2 atoms per unit cell; packing fraction = 68%
- Face-Centred Cubic (FCC): 4 atoms per unit cell; packing fraction = 74% (most efficient)

Lattice parameters: lattice constant a is the edge length of the unit cell.
For SC: atomic radius r = a/2
For BCC: r = a√3/4
For FCC: r = a√2/4 = a/(2√2)

Miller Indices: Used to describe crystal planes and directions.
Steps to find Miller indices: take intercepts on axes, take reciprocals, clear fractions.
E.g., plane cutting x at 1, y at 2, z at ∞ → Miller indices (210).

Bragg's Law: X-ray diffraction by crystal planes satisfies:
2d sin θ = nλ
where d = interplanar spacing, θ = Bragg angle (glancing angle), λ = X-ray wavelength.
This is used to determine crystal structure and interplanar spacing.

Interplanar spacing for cubic system: d_hkl = a/√(h² + k² + l²)

Applications: Identification of crystal structures of metals and semiconductors,
determination of bond lengths in materials science."""
    },
]


# ── Agent Factory ───────────────────────────────────────────────────────────────
def make_agent():
    llm      = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # Build ChromaDB knowledge base
    client = chromadb.Client()
    try:
        client.delete_collection("capstone_kb")
    except Exception:
        pass
    collection = client.create_collection("capstone_kb")

    texts = [d["text"] for d in DOCUMENTS]
    collection.add(
        documents=texts,
        embeddings=embedder.encode(texts).tolist(),
        ids=[d["id"] for d in DOCUMENTS],
        metadatas=[{"topic": d["topic"]} for d in DOCUMENTS],
    )

    FAITHFULNESS_THRESHOLD = 0.7
    MAX_EVAL_RETRIES       = 2

    # ── Node Functions ───────────────────────────────────────────────────────────

    def memory_node(state: CapstoneState) -> dict:
        msgs = state.get("messages", [])
        msgs = msgs + [{"role": "user", "content": state["question"]}]
        if len(msgs) > 6:
            msgs = msgs[-6:]
        # Extract user name if mentioned
        user_name = state.get("user_name", "")
        q_lower = state["question"].lower()
        if "my name is" in q_lower:
            try:
                name = state["question"].split("my name is", 1)[1].strip().split()[0].capitalize()
                user_name = name
            except Exception:
                pass
        return {"messages": msgs, "user_name": user_name}

    def router_node(state: CapstoneState) -> dict:
        question = state["question"]
        messages = state.get("messages", [])
        recent   = "; ".join(
            f"{m['role']}: {m['content'][:60]}" for m in messages[-3:-1]
        ) or "none"

        prompt = f"""You are a router for a B.Tech Engineering Physics Study Buddy chatbot.

Available options:
- retrieve: search the knowledge base for physics concepts, formulas, derivations, or explanations
- memory_only: answer from conversation history (e.g. "what did you just explain?", "say that again")
- tool: use tools for (1) current date/time or exam countdown queries, OR (2) web search for topics NOT in the knowledge base (recent discoveries, external resources, unseen topics)

Recent conversation: {recent}
Current question: {question}

Reply with ONLY one word: retrieve / memory_only / tool"""

        decision = llm.invoke(prompt).content.strip().lower()
        if "memory" in decision:   decision = "memory_only"
        elif "tool" in decision:   decision = "tool"
        else:                      decision = "retrieve"
        return {"route": decision}

    def retrieval_node(state: CapstoneState) -> dict:
        q_emb   = embedder.encode([state["question"]]).tolist()
        results = collection.query(query_embeddings=q_emb, n_results=3)
        chunks  = results["documents"][0]
        topics  = [m["topic"] for m in results["metadatas"][0]]
        context = "\n\n---\n\n".join(
            f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks))
        )
        return {"retrieved": context, "sources": topics}

    def skip_retrieval_node(state: CapstoneState) -> dict:
        return {"retrieved": "", "sources": []}

    def tool_node(state: CapstoneState) -> dict:
        question  = state["question"].lower()
        tool_result = ""
        try:
            # Tool 1: datetime — exam countdowns and current date/time
            if any(kw in question for kw in ["today", "date", "time", "day", "exam", "days left", "how long"]):
                now  = datetime.datetime.now()
                tool_result = (
                    f"Current date and time: {now.strftime('%A, %d %B %Y, %I:%M %p')}. "
                    "Use this to help the student calculate how many days are left until their exam "
                    "or plan their study schedule."
                )
            else:
                # Tool 2: DuckDuckGo web search — for topics beyond the knowledge base
                search = DuckDuckGoSearchRun()
                results = search.run(state["question"])
                tool_result = f"Web Search Results:\n{results}"
        except Exception as e:
            tool_result = f"Tool encountered an issue: {str(e)}. Please try rephrasing your question."
        return {"tool_result": tool_result}

    def answer_node(state: CapstoneState) -> dict:
        question     = state["question"]
        retrieved    = state.get("retrieved", "")
        tool_result  = state.get("tool_result", "")
        messages     = state.get("messages", [])
        eval_retries = state.get("eval_retries", 0)
        user_name    = state.get("user_name", "")

        name_str = f" You are speaking with {user_name}." if user_name else ""

        context_parts = []
        if retrieved:    context_parts.append(f"KNOWLEDGE BASE:\n{retrieved}")
        if tool_result:  context_parts.append(f"TOOL RESULT:\n{tool_result}")
        context = "\n\n".join(context_parts)

        if context:
            system_content = f"""You are PhysicsGuru, a B.Tech Engineering Physics Study Buddy assistant.{name_str}
Your knowledge base covers: Units & Dimensions, Newton's Laws, Work-Energy, Oscillations & SHM,
Wave Optics, Electrostatics, Current Electricity, Electromagnetism, Modern Physics (Quantum, Photoelectric Effect, Bohr Model),
Thermodynamics, Lasers & Fiber Optics, and Crystal Structure.

STRICT RULES:
1. Answer ONLY using information from the context provided below. Do NOT use knowledge from your training data.
2. If the answer is not in the context, say exactly: "I don't have that in my knowledge base. Please consult your textbook or ask your professor."
3. Never fabricate formulas, constants, or numerical values.
4. If the context is a web search result, clearly mention that the information is from the web.
5. Be concise, clear, and student-friendly. Use bullet points for steps and formulas where helpful.

Context:
{context}"""
        else:
            system_content = f"""You are PhysicsGuru, a B.Tech Engineering Physics Study Buddy.{name_str}
Answer based only on the conversation history. If you cannot answer from history, say so clearly."""

        if eval_retries > 0:
            system_content += (
                "\n\nIMPORTANT: Your previous answer did not meet quality standards. "
                "Use ONLY information explicitly stated in the context above. "
                "If the answer is absent from the context, admit it honestly."
            )

        lc_msgs = [SystemMessage(content=system_content)]
        for msg in messages[:-1]:
            if msg["role"] == "user":
                lc_msgs.append(HumanMessage(content=msg["content"]))
            else:
                lc_msgs.append(AIMessage(content=msg["content"]))
        lc_msgs.append(HumanMessage(content=question))

        response = llm.invoke(lc_msgs)
        return {"answer": response.content}

    def eval_node(state: CapstoneState) -> dict:
        answer  = state.get("answer", "")
        context = state.get("retrieved", "")[:500]
        retries = state.get("eval_retries", 0)

        if not context:
            return {"faithfulness": 1.0, "eval_retries": retries + 1}

        prompt = f"""Rate faithfulness: does this answer use ONLY information from the context?
Reply with ONLY a number between 0.0 and 1.0.
1.0 = fully faithful. 0.5 = some hallucination. 0.0 = mostly hallucinated.

Context: {context}
Answer: {answer[:300]}"""

        try:
            score = float(
                llm.invoke(prompt).content.strip().split()[0].replace(",", ".")
            )
            score = max(0.0, min(1.0, score))
        except Exception:
            score = 0.5

        gate = "✅" if score >= FAITHFULNESS_THRESHOLD else "⚠️"
        print(f"  [eval] Faithfulness: {score:.2f} {gate}")
        return {"faithfulness": score, "eval_retries": retries + 1}

    def save_node(state: CapstoneState) -> dict:
        messages = state.get("messages", [])
        messages = messages + [{"role": "assistant", "content": state["answer"]}]
        return {"messages": messages}

    # ── Routing Decisions ────────────────────────────────────────────────────────

    def route_decision(state: CapstoneState) -> str:
        route = state.get("route", "retrieve")
        if route == "tool":         return "tool"
        if route == "memory_only":  return "skip"
        return "retrieve"

    def eval_decision(state: CapstoneState) -> str:
        score   = state.get("faithfulness", 1.0)
        retries = state.get("eval_retries", 0)
        if score >= FAITHFULNESS_THRESHOLD or retries >= MAX_EVAL_RETRIES:
            return "save"
        return "answer"

    # ── Graph Assembly ───────────────────────────────────────────────────────────

    graph = StateGraph(CapstoneState)

    graph.add_node("memory",   memory_node)
    graph.add_node("router",   router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip",     skip_retrieval_node)
    graph.add_node("tool",     tool_node)
    graph.add_node("answer",   answer_node)
    graph.add_node("eval",     eval_node)
    graph.add_node("save",     save_node)

    graph.set_entry_point("memory")
    graph.add_edge("memory", "router")

    graph.add_conditional_edges(
        "router", route_decision,
        {"retrieve": "retrieve", "skip": "skip", "tool": "tool"}
    )

    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip",     "answer")
    graph.add_edge("tool",     "answer")
    graph.add_edge("answer",   "eval")

    graph.add_conditional_edges(
        "eval", eval_decision,
        {"answer": "answer", "save": "save"}
    )

    graph.add_edge("save", END)

    app = graph.compile(checkpointer=MemorySaver())
    print("✅ Graph compiled successfully!")
    return app, embedder, collection
