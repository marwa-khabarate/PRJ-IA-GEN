"""Annotations du pilote. Les deux versions d’un thème restent dans le même lot."""

TRAIN = {
    2: ("Où relever le modèle et le numéro de série", "Quel support porte les identifiants constructeur",
        "Quelle plaque lire pour identifier la machine"),
    8: ("Comment vérifier que j’applique la bonne version de la procédure", "Faut-il contrôler l’édition de la fiche",
        "Comment savoir si la procédure disponible est à jour"),
    9: ("Où vérifier la référence d’une pièce avant de la demander", "Comment confirmer le numéro du composant",
        "Quelle référence relever avant une demande de pièce"),
    10: ("Que faire si j’observe des traces inhabituelles à l’extérieur", "Comment signaler une anomalie visible sur le carter",
         "Que relever lors d’une inspection extérieure"),
    12: ("Quelle information joindre au compte rendu pour identifier la machine", "Quel matériel renseigner dans le rapport",
         "Comment désigner la machine concernée dans le compte rendu"),
    13: ("Où consulter le calendrier des contrôles planifiés", "Comment vérifier la prochaine échéance préventive",
         "Quel calendrier utiliser pour les contrôles de l’atelier"),
}
VALIDATION = {
    3: ("Où vérifier si le matériel est affecté à cet atelier", "Quel registre donne la liste des appareils de l’atelier"),
    15: ("À quels identifiants rattacher un compte rendu archivé", "Comment classer le rapport pour le retrouver plus tard"),
}
TEST = {
    1: ("Que signifie E17 sur {model} ?", "Le panneau de {model} affiche E17. Quelle action indique le manuel ?",
        "Sur {model}, à quel problème correspond l’alarme E17 et à qui le signaler si nécessaire ?"),
    4: ("Que faut-il consigner lors du passage de ronde sur {model} ?",
        "Pour {model}, dans quel journal noter l’état du panneau observé à une heure donnée ?"),
    5: ("Quelles informations conserver après une intervention sur {model} ?",
        "Que faut-il écrire dans le journal des interventions pour retracer les travaux sur {model} ?"),
    6: ("Comment prendre des clichés lisibles du panneau et de l’identification de {model} ?",
        "Si l’écran et la plaque de {model} sont difficiles à cadrer ensemble, comment faire les photos ?"),
    7: ("Qu’envoyer au responsable quand {model} affiche une alarme ?",
        "Pour signaler un problème sur {model}, quelles preuves faut-il transmettre à la maintenance ?"),
    11: ("Quels champs relever lorsqu’un code apparaît pour {model} ?",
         "Que faut-il noter dans le journal des alarmes de {model}, en plus du code ?"),
    14: ("Comment vérifier l’identité de {model} au moment de la réception ?",
         "À la livraison de {model}, quel document comparer avec la plaque signalétique ?"),
}
TEMPLATES = (
    "{intent} pour {model} ?",
    "Je travaille sur {model}. {intent} ?",
    "Concernant {model}, {intent} ?",
    "Dans le manuel de {model}, {intent} ?",
    "Pour une intervention sur {model}, {intent} ?",
)


def annotations(family, model):
    for split, topics in (("train", TRAIN), ("validation", VALIDATION), ("test", TEST)):
        for number, intents in topics.items():
            if split == "train":
                questions = [template.format(intent=intent, model=model) for intent in intents for template in TEMPLATES]
            else:
                questions = [intent.format(model=model) if "{model}" in intent else f"{intent} pour {model} ?"
                             for intent in intents]
            for question in questions:
                yield {"split": split, "question": question, "family": family,
                       "document_id": f"{model}-{number:02}", "synthetic": split == "train"}
