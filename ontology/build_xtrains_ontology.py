"""Build the XTRAINS ontology with owlready2, save it as RDF/XML, and sanity-check
the justification example from the AAAI-21 paper (Figure 7):

    ABox = { ¬PassengerTrain(i1), LongTrain(i1), FreightTrain(i1) }
    expected entailment: TypeB(i1)

Usage:  python build_xtrains_ontology.py   (needs owlready2; HermiT needs Java)

This is a transcription of Fig. 6 of the XTRAINS dataset report (arXiv:2012.12115).
The authors did not publish an OWL file. Verify before relying on it.
"""
from owlready2 import (get_ontology, Thing, ObjectProperty, AllDisjoint, Not,
                       GeneralClassAxiom, sync_reasoner_hermit)

IRI = "http://xtrains.di.fct.unl.pt/ontology"
onto = get_ontology(IRI + "#")

with onto:
    class has(ObjectProperty):
        pass

    class Train(Thing): pass
    class Wagon(Thing): pass
    class Locomotive(Thing): pass
    class EmptyWagon(Wagon): pass
    class PassengerCar(Wagon): pass
    class FreightWagon(Wagon): pass
    class ReinforcedCar(Wagon): pass
    class LongWagon(Wagon): pass
    class OpenRoofCar(Wagon): pass
    class TypeA(Thing): pass
    class TypeB(Thing): pass
    class TypeC(Thing): pass
    class WarTrain(Thing): pass
    class EmptyTrain(Thing): pass
    class PassengerTrain(Thing): pass
    class LongFreightTrain(Thing): pass
    class LongTrain(Thing): pass
    class FreightTrain(Thing): pass
    class RuralTrain(Thing): pass
    class MixedTrain(Thing): pass

    # role
    has.domain = [Train]
    has.range = [Wagon | Locomotive]

    # trains
    Train.equivalent_to.append(has.some(Wagon | Locomotive))
    Train.is_a.append(has.max(4, Wagon))
    AllDisjoint([Wagon, Locomotive])

    # wagons
    Wagon.equivalent_to.append(EmptyWagon | PassengerCar | FreightWagon)
    AllDisjoint([EmptyWagon, PassengerCar, FreightWagon])

    # train types
    TypeA.equivalent_to.append(WarTrain | EmptyTrain)
    TypeB.equivalent_to.append(PassengerTrain | LongFreightTrain)
    TypeC.equivalent_to.append(RuralTrain | MixedTrain)

    # intermediate concepts (general class axioms: complex ⊑ named)
    GeneralClassAxiom(has.some(ReinforcedCar) & has.some(PassengerCar)).is_a.append(WarTrain)
    EmptyTrain.equivalent_to.append(has.only(EmptyWagon | Locomotive) & has.some(EmptyWagon))
    GeneralClassAxiom(has.some(PassengerCar & LongWagon) | has.min(2, PassengerCar)).is_a.append(PassengerTrain)
    LongFreightTrain.equivalent_to.append(LongTrain & FreightTrain)
    GeneralClassAxiom(has.min(2, LongWagon) | has.min(3, Wagon)).is_a.append(LongTrain)
    GeneralClassAxiom(has.min(2, FreightWagon)).is_a.append(FreightTrain)
    GeneralClassAxiom(has.some(EmptyWagon) & has.some(PassengerCar | FreightWagon)
                      & Not(has.some(LongWagon))).is_a.append(RuralTrain)
    GeneralClassAxiom(has.some(FreightWagon) & has.some(PassengerCar) & has.some(EmptyWagon)).is_a.append(MixedTrain)

onto.save(file="xtrains_ontology.owl", format="rdfxml")
print("saved xtrains_ontology.owl")

# --- sanity check: the paper's Figure 7 example -----------------------------
with onto:
    i1 = Train("i1")
    i1.is_a.append(LongTrain)
    i1.is_a.append(FreightTrain)
    i1.is_a.append(Not(PassengerTrain))

try:
    with onto:
        sync_reasoner_hermit(infer_property_values=False, debug=0)
    print("i1 inferred types:", [c.name for c in i1.is_a if hasattr(c, "name")])
    print("TypeB(i1) entailed:", TypeB in i1.is_a or TypeB in i1.INDIRECT_is_a)
    print("LongFreightTrain(i1) entailed:", LongFreightTrain in i1.INDIRECT_is_a)
except Exception as e:
    print("reasoner not run:", e)
