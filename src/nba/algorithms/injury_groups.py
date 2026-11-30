"""Research crosswalk for public NBA text, adapted from the IOC 2020 surveillance framework.

Not formal OSIICS codes or clinician-reviewed diagnoses. Keep location, pathology,
procedure and named structure separate. Multiple explicit findings stay visible.
"""

import re

REGIONS = {
    "head/face": (
        r"head\b|face|facial|nose|nasal|orbit|eye|retin|cornea|concuss|jaw|"
        r"dental|tooth|teeth|lip\b|cheek|skull|chin\b|mouth|\bear\b"
    ),
    "neck": r"neck|cervical|whiplash",
    "shoulder": r"shoulder|rotator cuff|glenoid|clavicl|acromio|deltoid muscle",
    "upper arm": r"upper arm|humer|biceps|triceps",
    "elbow": r"elbow|olecranon",
    "forearm": r"forearm|radius|distal ulna",
    "wrist": r"wrist|scaphoid|scapholunate|\bcarpal(?!s? tunnel)",
    "hand/fingers": r"hand|finger|thumb|metacarp|pinky|pinkie|knuckle",
    "chest/trunk": (
        r"chest|rib\b|ribs\b|sternum|pectoral|abdomen|"
        r"abdominal|oblique|core muscle|thorax"
    ),
    "back/spine": r"back|lumbar|spine|spinal|thoracic|sacrum|sacroiliac|disc\b|disk\b|coccyx",
    "hip/groin": r"hip|groin|adductor|glute|pelvi|pubi|sports hernia",
    "thigh": r"thigh|hamstring|quadricep|\bquad\b|rectus femoris",
    "knee": r"knee|patell|menisc|\b[amp]cl\b|\blcl\b|cruciate|femoral condyle",
    "lower leg": r"lower leg|calf|achilles|gastrocnem|soleus|shin\b|fibula|tibia(?!lis)|peroneal",
    "ankle": r"ankle|syndesmo|talus|talar|atfl",
    "foot/toes": (
        r"foot|feet|toe\b|toes\b|plantar|metatars|navicular|"
        r"sesamoid|calcane|heel|lisfranc|cuboid"
    ),
}

ILLNESS = (
    r"illness|covid|influenza|\bflu\b|viral|virus|infection|gastroenteritis|migraine|"
    r"asthma|bronchitis|pneumonia|appendic|kidney stone|allerg|strep|fever|\bsick\b"
)
PROCEDURE = r"surger|surgic|repair|reconstruct|arthroscop|meniscectomy|operativ|procedure|\bscope\b"
ACL = r"\bacl\b|anterior cruciate"
TENDON = r"tendon|achilles|tendin|rotator cuff|central slip|extensor hood"
LIGAMENT = r"ligament|\b(?:acl|mcl|pcl|lcl|ucl|atfl)\b|cruciate|joint capsule"
MUSCLE = (
    r"muscle|hamstring|quad|calf|soleus|gastrocnem|adductor|"
    r"oblique|biceps|triceps|glute|pectoral|hip flexor"
)
TEAR = r"tear|torn|ruptur|avulsion"


def classify(description):
    text = (
        re.sub(r"non[- ]?covid", "", description.lower())
        .replace("back-to-back", "")
        .replace("back to back", "")
    )
    text = re.sub(r"(metatarsal|fibular?|radial|humeral|femoral) head", r"\1", text)
    has = lambda pattern: bool(re.search(pattern, text))  # noqa: E731
    regions = [r for r, pattern in REGIONS.items() if has(pattern)]
    surgery = has(PROCEDURE)
    labels = []

    def add(name, condition):
        if condition:
            labels.append(name)

    add("illness", has(ILLNESS))
    add("vascular/medical", has(r"thrombo|blood clot|embolism|cardiac|heart condition|sickle cell"))
    add("brain/concussion", has(r"concuss"))
    add("nerve", has(r"nerve|neuropath|radicul|sciatic|stinger"))
    add("bone stress", has(r"stress (?:fracture|reaction|response|injury)|bone stress"))
    add("fracture", has(r"fractur|broken") and "bone stress" not in labels)
    add("bone bruise", has(r"bone (?:bruise|contusion)|osseous contusion"))
    add("meniscus/cartilage/labrum", has(r"menisc|cartilage|chondral|chondromalacia|labrum|labral"))
    add("disc", has(r"\bdisc\b|\bdisk\b|annular fissure"))
    add("joint instability", has(r"dislocat|sublux"))
    add("ligament/capsule", has(LIGAMENT) or has(r"sprain|turf toe|capsulitis|plantar plate"))
    add(
        "tendon disorder",
        has(TENDON)
        and (
            has(TEAR)
            or surgery
            or has(r"strain|tendonopathy|tendinitis|tendonitis|tendinosis|tendinopathy|tendinopath")
        ),
    )
    add("muscle/strain", (has(r"strain|pulled") or (has(MUSCLE) and has(TEAR))) and not has(TENDON))
    add(
        "soft-tissue contusion",
        has(r"contusion|bruis|hip.{0,4}pointer") and "bone bruise" not in labels,
    )
    add("fascia", has(r"fasciitis|fasciosis|plantar fascia"))
    add("skin/wound", has(r"lacerat|abrasion|blister|burn\b|wound|stitches"))
    add("bursa/synovium", has(r"bursitis|synovitis"))
    add("eye/dental/organ", has(r"retina|cornea|dental|tooth|teeth|pneumothorax|lacerated kidney"))
    add(
        "other named condition",
        has(r"whiplash|hyperextension|sports hernia|appendectomy|iritis|sesamoiditis"),
    )
    if not labels:
        if surgery:
            labels = ["procedure only"]
        elif has(
            r"sore|pain|tight|spasm|swelling|inflam|effusion|discomfort|"
            r"stiff|irritat|impingement|edema|tender"
        ):
            labels = ["symptom only"]
        elif has(r"recovery|management|maintenance|rehab|recondition|return to"):
            labels = ["management only"]
        else:
            labels = ["unspecified/other"]
    # Subtype is for explicit structure + wording, never inferred from time lost.
    structures = []
    for name, pattern in [("ACL", ACL), ("Achilles", r"achilles")]:
        if has(pattern):
            # Don't attribute another listed structure's surgery/tear to this one.
            qualifier = "mentioned"
            if not has(r"\band\b|\+|/|,"):
                qualifier = "tear or operation" if has(TEAR) or surgery else "other mention"
            structures.append(name + " " + qualifier)
    if "ankle" in regions and has(r"sprain"):
        structures.append("ankle sprain")
    return (
        " + ".join(regions) or "not specified",
        " + ".join(labels),
        surgery,
        " + ".join(structures),
    )
