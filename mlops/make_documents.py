"""Generate synthetic French and English documents with Faker, and their annotations.

Every person, number and address is invented. The annotated box of each sensitive value is
exact, because the generator draws the text itself.
"""

import argparse
import random
from pathlib import Path

from faker import Faker
from PIL import Image as PilImage
from PIL import ImageDraw, ImageFont

from mlops.common import DATA, Sample, Target, save

FONTS = ("DejaVuSans.ttf", "DejaVuSerif.ttf", "LiberationSans-Regular.ttf", "DejaVuSansMono.ttf")
Piece = tuple[str, str | None]  # text, and kind of sensitive element if it is one


def moroccan_id(generator: random.Random) -> str:
    letters = "".join(generator.choices("ABCDEFGHJKLMPQRSTUVWXZ", k=generator.choice((1, 2))))
    return f"{letters}{generator.randint(10_000, 999_999)}"


def phone(generator: random.Random) -> str:
    digits = [f"{generator.randint(0, 99):02d}" for _ in range(4)]
    prefix = generator.choice(("06", "07", "05"))
    if generator.random() < 0.3:
        return f"+212 {prefix[1]}{digits[0][0]} {digits[1]} {digits[2]} {digits[3]}{digits[0][1]}"
    return " ".join([prefix, *digits])


def french(fake: Faker, g: random.Random) -> list[list[Piece]]:
    return [
        [("ATTESTATION DE TRAVAIL", None)],
        [("Référence : ", None), (f"DOC-{g.randint(100, 999)}", None)],
        [("Nom complet : ", None), (f"{fake.first_name()} {fake.last_name()}", "name")],
        [("Né(e) le ", None), (fake.date_of_birth().strftime("%d/%m/%Y"), "date_of_birth")],
        [("CIN : ", None), (moroccan_id(g), "id_card")],
        [("Adresse : ", None), (fake.street_address().replace("\n", " "), "address")],
        [("Téléphone : ", None), (phone(g), "phone")],
        [("Courriel : ", None), (fake.email(), "email")],
        [("Le dossier a été validé par ", None), (fake.name(), "name"), (" ce matin.", None)],
        [("IBAN : ", None), (fake.iban(), "iban")],
        [("Montant total : ", None), (f"{g.randint(100, 9999)},00 MAD", None)],
        [("Merci de conserver ce document.", None)],
    ]


def english(fake: Faker, g: random.Random) -> list[list[Piece]]:
    return [
        [("EMPLOYMENT CERTIFICATE", None)],
        [("Reference: ", None), (f"DOC-{g.randint(100, 999)}", None)],
        [("Full name: ", None), (f"{fake.first_name()} {fake.last_name()}", "name")],
        [("Date of birth: ", None), (fake.date_of_birth().strftime("%d/%m/%Y"), "date_of_birth")],
        [("Address: ", None), (fake.street_address().replace("\n", " "), "address")],
        [("Phone: ", None), (phone(g), "phone")],
        [("Email: ", None), (fake.email(), "email")],
        [("The file was approved by ", None), (fake.name(), "name"), (" this morning.", None)],
        [("IBAN: ", None), (fake.iban(), "iban")],
        [("Total amount: ", None), (f"{g.randint(100, 9999)}.00 MAD", None)],
        [("Please keep this document.", None)],
    ]


def draw(lines: list[list[Piece]], g: random.Random) -> tuple[PilImage.Image, list[Target]]:
    size = g.choice((16, 20, 26))
    font = ImageFont.truetype(g.choice(FONTS), size)
    image = PilImage.new(
        "RGB", (size * 42, size * 2 * (len(lines) + 2)), g.choice(("white", "#f3efe4"))
    )
    canvas = ImageDraw.Draw(image)
    targets = []
    for number, line in enumerate(lines, start=1):
        x, y = float(size * 2), number * size * 2
        for text, kind in line:
            if kind:
                box = canvas.textbbox((x, y), text, font=font)
                bbox = (int(box[0]), int(box[1]), int(box[2]) + 1, int(box[3]) + 1)
                tags = [kind, "small_text" if size == 16 else "normal_text"]
                targets.append(Target(bbox=bbox, label=kind, tags=tags))
            canvas.text((x, y), text, fill=g.choice(("black", "#202a44")), font=font)
            x += canvas.textlength(text, font=font)
    return image, targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    folder = DATA / "documents" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    samples = []
    for number in range(args.count):
        generator = random.Random(number)
        is_french = number % 2 == 0
        fake = Faker("fr_FR" if is_french else "en_GB")
        fake.seed_instance(number)
        image, targets = draw((french if is_french else english)(fake, generator), generator)
        name = f"{number:03d}-{'fr' if is_french else 'en'}.png"
        image.save(folder / name)
        for target in targets:
            target.tags.append("french" if is_french else "english")
        split = "validation" if number % 3 == 0 else "test"
        samples.append(Sample(image=str(Path("images") / name), split=split, targets=targets))
    save("documents", samples)
    print(f"{len(samples)} documents, {sum(len(s.targets) for s in samples)} sensitive values")


if __name__ == "__main__":
    main()
