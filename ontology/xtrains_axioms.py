"""XTRAINS ontology as a list of individually addable axioms (for justification search).

Each entry is (label in DL notation, function(C, has) that asserts the axiom), where C is a
dict of the named classes. Transcribed from Fig. 6 of arXiv:2012.12115 (same content as
xtrains_ontology.ofn). Building a sub-ontology from any subset of AXIOMS lets us test which
axioms are needed for an entailment (axiom pinpointing, Horridge 2011, contraction phase).
"""
from owlready2 import World, Thing, ObjectProperty, AllDisjoint, Not, GeneralClassAxiom, sync_reasoner_hermit, OwlReadyInconsistentOntologyError

CLASS_NAMES=['Train','Wagon','Locomotive','EmptyWagon','PassengerCar','FreightWagon','ReinforcedCar','LongWagon',
             'OpenRoofCar','TypeA','TypeB','TypeC','WarTrain','EmptyTrain','PassengerTrain','LongFreightTrain',
             'LongTrain','FreightTrain','RuralTrain','MixedTrain']
WAGON_SUBS=['EmptyWagon','PassengerCar','FreightWagon','ReinforcedCar','LongWagon','OpenRoofCar']

AXIOMS=[
 ("∃has ⊑ Train (domain)",                      lambda C,h: setattr(h,'domain',[C['Train']])),
 ("∃has⁻ ⊑ Wagon ⊔ Locomotive (range)",          lambda C,h: setattr(h,'range',[C['Wagon']|C['Locomotive']])),
 ("Train ≡ ∃has.(Wagon ⊔ Locomotive)",            lambda C,h: C['Train'].equivalent_to.append(h.some(C['Wagon']|C['Locomotive']))),
 ("Train ⊑ ≤4 has.Wagon",                         lambda C,h: C['Train'].is_a.append(h.max(4,C['Wagon']))),
 ("Wagon ⊓ Locomotive ⊑ ⊥",                       lambda C,h: AllDisjoint([C['Wagon'],C['Locomotive']])),
 ("Wagon ≡ EmptyWagon ⊔ PassengerCar ⊔ FreightWagon", lambda C,h: C['Wagon'].equivalent_to.append(C['EmptyWagon']|C['PassengerCar']|C['FreightWagon'])),
 ("ReinforcedCar ⊑ Wagon",                        lambda C,h: C['ReinforcedCar'].is_a.append(C['Wagon'])),
 ("PassengerCar ⊑ Wagon",                         lambda C,h: C['PassengerCar'].is_a.append(C['Wagon'])),
 ("EmptyWagon ⊑ Wagon",                           lambda C,h: C['EmptyWagon'].is_a.append(C['Wagon'])),
 ("LongWagon ⊑ Wagon",                            lambda C,h: C['LongWagon'].is_a.append(C['Wagon'])),
 ("FreightWagon ⊑ Wagon",                         lambda C,h: C['FreightWagon'].is_a.append(C['Wagon'])),
 ("OpenRoofCar ⊑ Wagon",                          lambda C,h: C['OpenRoofCar'].is_a.append(C['Wagon'])),
 ("EmptyWagon, PassengerCar, FreightWagon pairwise disjoint", lambda C,h: AllDisjoint([C['EmptyWagon'],C['PassengerCar'],C['FreightWagon']])),
 ("TypeA ≡ WarTrain ⊔ EmptyTrain",                lambda C,h: C['TypeA'].equivalent_to.append(C['WarTrain']|C['EmptyTrain'])),
 ("TypeB ≡ PassengerTrain ⊔ LongFreightTrain",    lambda C,h: C['TypeB'].equivalent_to.append(C['PassengerTrain']|C['LongFreightTrain'])),
 ("TypeC ≡ RuralTrain ⊔ MixedTrain",              lambda C,h: C['TypeC'].equivalent_to.append(C['RuralTrain']|C['MixedTrain'])),
 ("∃has.ReinforcedCar ⊓ ∃has.PassengerCar ⊑ WarTrain", lambda C,h: GeneralClassAxiom(h.some(C['ReinforcedCar']) & h.some(C['PassengerCar'])).is_a.append(C['WarTrain'])),
 ("EmptyTrain ≡ ∀has.(EmptyWagon ⊔ Locomotive) ⊓ ∃has.EmptyWagon", lambda C,h: C['EmptyTrain'].equivalent_to.append(h.only(C['EmptyWagon']|C['Locomotive']) & h.some(C['EmptyWagon']))),
 ("∃has.(PassengerCar ⊓ LongWagon) ⊔ ≥2 has.PassengerCar ⊑ PassengerTrain", lambda C,h: GeneralClassAxiom(h.some(C['PassengerCar'] & C['LongWagon']) | h.min(2,C['PassengerCar'])).is_a.append(C['PassengerTrain'])),
 ("LongFreightTrain ≡ LongTrain ⊓ FreightTrain",  lambda C,h: C['LongFreightTrain'].equivalent_to.append(C['LongTrain'] & C['FreightTrain'])),
 ("≥2 has.LongWagon ⊔ ≥3 has.Wagon ⊑ LongTrain",  lambda C,h: GeneralClassAxiom(h.min(2,C['LongWagon']) | h.min(3,C['Wagon'])).is_a.append(C['LongTrain'])),
 ("≥2 has.FreightWagon ⊑ FreightTrain",           lambda C,h: GeneralClassAxiom(h.min(2,C['FreightWagon'])).is_a.append(C['FreightTrain'])),
 ("∃has.EmptyWagon ⊓ ∃has.(PassengerCar ⊔ FreightWagon) ⊓ ¬∃has.LongWagon ⊑ RuralTrain", lambda C,h: GeneralClassAxiom(h.some(C['EmptyWagon']) & h.some(C['PassengerCar']|C['FreightWagon']) & Not(h.some(C['LongWagon']))).is_a.append(C['RuralTrain'])),
 ("∃has.FreightWagon ⊓ ∃has.PassengerCar ⊓ ∃has.EmptyWagon ⊑ MixedTrain", lambda C,h: GeneralClassAxiom(h.some(C['FreightWagon']) & h.some(C['PassengerCar']) & h.some(C['EmptyWagon'])).is_a.append(C['MixedTrain'])),
]

def build(axiom_subset, abox, individual="i", iri="http://xtrains.di.fct.unl.pt/ontology#"):
    """Fresh World + ontology with the given TBox axioms and ABox assertions.
    abox: list of (label, fn(C, has, ind)) that assert class memberships on the individual.
    Returns (world, onto, C, ind)."""
    world=World(); onto=world.get_ontology(iri)
    with onto:
        has=type('has',(ObjectProperty,),{})
        C={n: type(n,(Thing,),{}) for n in CLASS_NAMES}
        for _,fn in axiom_subset: fn(C,has)
        ind=Thing(individual)
        for _,fn in abox: fn(C,has,ind)
    return world, onto, C, ind

def entails(axiom_subset, abox, target, individual="i", negated=False):
    """Does TBox-subset + ABox entail target(individual) (or ¬target(individual) if negated)?
    Returns (entailed: bool, consistent: bool). ¬target is entailed iff adding target(individual)
    makes the ontology inconsistent."""
    if negated:
        abox=list(abox)+[(f"{target}({individual})", lambda C,h,i: i.is_a.append(C[target]))]
    world, onto, C, ind = build(axiom_subset, abox, individual)
    try:
        with onto: sync_reasoner_hermit(world, infer_property_values=False, debug=0)
    except OwlReadyInconsistentOntologyError:
        # negated mode: inconsistency after adding target(individual) means ¬target is entailed
        # (the caller has already verified the base ABox is consistent)
        return (True, True) if negated else (True, False)
    if negated: return False, True
    return (C[target] in ind.INDIRECT_is_a) or (C[target] in ind.is_a), True

def one_justification(abox, target, individual="i", log=print, negated=False):
    """Contraction phase of Horridge's algorithm: start from all axioms + ABox, drop each in
    turn if the entailment survives. Returns (justification list of labels, n_reasoner_calls),
    or (None, n) if the full ontology does not entail the target."""
    units=[('T',a) for a in AXIOMS]+[('A',a) for a in abox]
    def ent(us):
        return entails([a for k,a in us if k=='T'], [a for k,a in us if k=='A'], target, individual, negated)
    n=1
    if negated:  # first make sure the ABox itself is consistent
        _,cons=entails(AXIOMS, abox, target, individual, False); n+=1
        if not cons: log("  ! ABox is inconsistent with the ontology"); return 'INCONSISTENT', n
    e,cons=ent(units)
    if not cons: log("  ! ABox is inconsistent with the ontology"); return 'INCONSISTENT', n
    if not e: return None, n
    keep=list(units)
    for u in list(units):
        trial=[x for x in keep if x is not u]
        n+=1; e,_=ent(trial)
        if e: keep=trial
    return [a[0] for k,a in keep], n
