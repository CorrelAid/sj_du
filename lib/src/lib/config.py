from typing import Optional
from pydantic import BaseModel, Field, field_validator, PlainValidator, ConfigDict
from typing import Annotated
from datetime import datetime, date, time

### API info ###
####################
MODAL_WORKSPACE = "correlaid"

PIXTRAL_MODEL_NAME = "RedHatAI/pixtral-12b-quantized.w4a16"
MODAL_PIXTRAL_APP_NAME = "cdl-genial-sozial-du-pixtral"
MODAL_PIXTRAL_FUNCTION_NAME = "serve"
environment = None
prefix = MODAL_WORKSPACE + (f"-{environment}" if environment else "")
MODAL_PIXTRAL_URL = f"https://{prefix}--{MODAL_PIXTRAL_APP_NAME}-{MODAL_PIXTRAL_FUNCTION_NAME}.modal.run/v1"

MISTRAL_SMALL_MODEL_NAME = (
    "RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16"
)
MODAL_MISTRAL_SMALL_APP_NAME = "cdl-genial-sozial-du-mistral-small"
MODAL_MISTRAL_SMALL_FUNCTION_NAME = "serve"
environment = None
prefix = MODAL_WORKSPACE + (f"-{environment}" if environment else "")
MODAL_MISTRAL_SMALL_URL = f"https://{prefix}--{MODAL_MISTRAL_SMALL_APP_NAME}-{MODAL_MISTRAL_SMALL_FUNCTION_NAME}.modal.run/v1"

SWIN_MODEL_NAME = "caidas/swin2SR-classical-sr-x4-64"
MODAL_SWIN_APP_NAME = "cdl-genial-sozial-du-swin"
MODAL_SWIN_FUNCTION_NAME = "swin"
MODAL_SWIN_URL = f"https://{prefix}--{MODAL_SWIN_FUNCTION_NAME}.modal.run"


YOLO_MODEL_NAME = "yolo11n.pt"
MODAL_YOLO_APP_NAME = "cdl-genial-sozial-du-yolo"
MODAL_YOLO_FUNCTION_NAME = "yolo"
MODAL_YOLO_URL = f"https://{prefix}--{MODAL_YOLO_FUNCTION_NAME}.modal.run"

### Misc experiment info ###
####################

few_shot_ids = [558403, 560263, 560267]

few_shot_ids_wage_exp = [
    492683, # minus sign at beginning
    490954, # half outside of box
    483146, # empty
    458427, # very handwritten
    499365 # normal
]

### Segmentation ###
####################
field_height = 4.1
gap_y = 0.2
form_min_x = 5.5
form_full_width = 89.2

start_schüler = 11
width_left_data = 9.7

start_arbeitgeber = 26.3

start_überweiser = 50.6

start_working_time = 60
field_height_work = 3.3


# relative position data of the regions of interest corresponding to information on the form
# some segments dont correspond to a field but contain two fields -> subfields
segment_config = [
    {
        "id": "abweichendes_datum",
        "x_percent": form_min_x,
        "y_percent": 5,
        "width_percent": 23.6,
        "height_percent": 4.5,
    },
    {
        "id": "referenznummer",
        "x_percent": 78.5,
        "y_percent": 3.2,
        "width_percent": 12,
        "height_percent": 3,
    },
    {
        "id": "schule",
        "x_percent": form_min_x,
        "y_percent": start_schüler,
        "width_percent": 78,
        "height_percent": field_height,
    },
    {
        "id": "klasse",
        "x_percent": 85,
        "y_percent": start_schüler - 0.5,
        "width_percent": width_left_data,
        "height_percent": field_height + 0.5,
    },
    {
        "id": "schüler_name",
        "x_percent": form_min_x,
        "y_percent": start_schüler + field_height + gap_y,
        "width_percent": form_full_width,
        "height_percent": field_height,
        "subfields": ["schüler_vorname", "schüler_nachname"],
    },
    {
        "id": "schüler_telefon",
        "x_percent": form_min_x,
        "y_percent": start_schüler + 2 * field_height + 2 * gap_y,
        "width_percent": 43,
        "height_percent": field_height,
    },
    {
        "id": "teilnehmer_anzahl",
        "x_percent": 85,
        "y_percent": (start_schüler + 2 * field_height + 2 * gap_y) - 0.5,
        "width_percent": width_left_data,
        "height_percent": field_height + 0.5,
    },
    {
        "id": "firma",
        "x_percent": form_min_x,
        "y_percent": start_arbeitgeber,
        "width_percent": form_full_width,
        "height_percent": field_height,
    },
    {
        "id": "arbeitgeber_name",
        "x_percent": form_min_x,
        "y_percent": start_arbeitgeber + field_height + gap_y,
        "width_percent": form_full_width,
        "height_percent": field_height,
        "subfields": ["arbeitgeber_vorname", "arbeitgeber_nachname"],
    },
    {
        "id": "arbeitgeber_e_mail",
        "x_percent": form_min_x,
        "y_percent": start_arbeitgeber + 2 * field_height + 2 * gap_y,
        "width_percent": form_full_width,
        "height_percent": field_height,
    },
    {
        "id": "arbeitgeber_straße",
        "x_percent": form_min_x,
        "y_percent": start_arbeitgeber + 3 * field_height + 3 * gap_y,
        "width_percent": form_full_width,
        "height_percent": field_height,
    },
    {
        "id": "arbeitgeber_ort",
        "x_percent": form_min_x,
        "y_percent": start_arbeitgeber + 4 * field_height + 4 * gap_y,
        "width_percent": 54,
        "height_percent": field_height,
        "subfields": ["arbeitgeber_plz", "arbeitgeber_ort"],
    },
    {
        "id": "arbeitgeber_einwilligung",
        "x_percent": 59.5,
        "y_percent": (start_arbeitgeber + 4 * field_height + 4 * gap_y) - 0.7,
        "width_percent": 35.5,
        "height_percent": field_height + 0.7,
    },
    {
        "id": "überweiser_name",
        "x_percent": form_min_x,
        "y_percent": start_überweiser,
        "width_percent": form_full_width,
        "height_percent": field_height,
        "subfields": ["überweiser_vorname", "überweiser_nachname"],
    },
    {
        "id": "überweiser_e_mail",
        "x_percent": form_min_x,
        "y_percent": start_überweiser + 1 * field_height + 1 * gap_y,
        "width_percent": form_full_width,
        "height_percent": field_height,
    },
    {
        "id": "überweiser_entspricht_arbeitgeber",
        "x_percent": 33,
        "y_percent": start_überweiser - 2.5,
        "width_percent": 22,
        "height_percent": 3.6,
    },
    {
        "id": "arbeitszeit",
        "x_percent": form_min_x,
        "y_percent": start_working_time,
        "width_percent": form_full_width,
        "height_percent": field_height_work,
        "subfields": ["arbeitet_von", "arbeitet_bis"],
    },
    {
        "id": "gesamtlohn_euro",
        "x_percent": 22.5,
        "y_percent": start_working_time + (field_height_work - 0.5),
        "width_percent": 15.4,
        "height_percent": field_height_work,
    },
    {
        "id": "tätigkeiten",
        "x_percent": 53.3,
        "y_percent": start_working_time + (field_height_work - 0.5),
        "width_percent": 41,
        "height_percent": field_height_work,
    },
    {
        "id": "schüler_einwilligung",
        "x_percent": form_min_x,
        "y_percent": 82.1,
        "width_percent": 4.9,
        "height_percent": field_height,
    },
]


given_name_desc = "Given name of a person"
surname_desc = "Surname of a person"
e_mail_desc = "A syntactically valid e-mail address"


def validate_postcode(value):
    if value is None:
        return value
    value = str(value)
    if not value.isdigit():
        raise ValueError("Postcode must contain only digits")
    if len(value) != 5:
        value = value.zfill(5)
    return value


def validate_telephone(value):
    if value is None:
        return value
    if not isinstance(value, str):
        value = str(value)
    return value.replace("/", "").replace(" ", "").replace("-", "")


def validate_date(value):
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    try:
        value = datetime.strptime(value, "%d.%m.%Y").date().strftime("%d.%m.%Y")
        return value
    except ValueError:
        raise ValueError("Date must be in the format dd.mm.yyyy")


def validate_time(value):
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    try:
        if len(value) < 4:
            value = value.zfill(4)
        parsed_time = datetime.strptime(value, "%H:%M").time()
        return parsed_time.strftime("%H:%M")
    except ValueError:
        raise ValueError("Time must be in the format hh:mm")


class Arbeitsvereinbarung(BaseModel):
    model_config = ConfigDict(strict=False)

    abweichendes_datum: Annotated[
        Optional[str], PlainValidator(validate_date)
    ] = Field(
        json_schema_extra={"translation": "abweichendes Datum"},
        description="Date as str in the format: dd.mm,yyyy",
    )
    referenznummer: int = Field(
        json_schema_extra={"translation": "Referenznummer"},
        description="Integer ID",
    )
    schule: str = Field(
        json_schema_extra={"translation": "Schule"},
        description="Name of a school",
    )
    klasse: str = Field(
        json_schema_extra={"translation": "Klasse"},
        description="Designation of a school class, consisting of numbers and optionally a letter at the end.",
    )
    schüler_vorname: str = Field(
        json_schema_extra={"translation": "Vorname Schüler"},
        description=given_name_desc,
    )
    schüler_nachname: str = Field(
        json_schema_extra={"translation": "Nachname Schüler"}, description=surname_desc
    )
    schüler_telefon: Annotated[
        Optional[str],
        PlainValidator(validate_telephone),
        Field(
            json_schema_extra={"translation": "Telefonnummer Schüler"},
            description="Telephone number",
        ),
    ]
    teilnehmer_anzahl: Optional[int] = Field(
        json_schema_extra={"translation": "Teilnehmer"}, description="Integer Number"
    )

    firma: Optional[str] = Field(
        json_schema_extra={"translation": "Firma"},
        description="Name of a company or organization.",
    )
    arbeitgeber_vorname: Optional[str] = Field(
        json_schema_extra={"translation": "Vorname Ansprechperson"},
        description=given_name_desc,
    )
    arbeitgeber_nachname: Optional[str] = Field(
        json_schema_extra={"translation": "Nachname Ansprechperson"},
        description=surname_desc,
    )
    arbeitgeber_e_mail: str = Field(
        json_schema_extra={"translation": "Mail Ansprechperson"},
        description=e_mail_desc,
    )
    arbeitgeber_straße: Optional[str] = Field(
        json_schema_extra={"translation": "Straße Ansprechperson"},
        description="Street name and house number",
    )
    arbeitgeber_plz: Annotated[
        str,
        PlainValidator(validate_postcode),
        Field(
            json_schema_extra={"translation": "PLZ Ansprechperson"},
            description="5 digit Postcode (PLZ)",
        ),
    ]
    arbeitgeber_ort: Optional[str] = Field(
        json_schema_extra={"translation": "Ort"}, description="Name of a city"
    )
    arbeitgeber_einwilligung: bool = Field(
        json_schema_extra={"translation": "yes"},
        description="Indicates whether the 'Ja' checkbox (located on the right) has been marked (checked) on the form.",
    )

    überweiser_entspricht_arbeitgeber: bool = Field(
        json_schema_extra={"translation": "einzahler"},
        description="Indicates whether the checkbox was marked (checked).",
    )

    überweiser_vorname: Optional[str] = Field(
        json_schema_extra={"translation": "Einzahler Vorname"},
        description=given_name_desc,
    )
    überweiser_nachname: Optional[str] = Field(
        json_schema_extra={"translation": "Einzahler nachname"},
        description=surname_desc,
    )
    überweiser_e_mail: Optional[str] = Field(
        json_schema_extra={"translation": "einzahler mail"}, description=e_mail_desc
    )

    arbeitet_von: Annotated[
        Optional[str],
        PlainValidator(validate_time),
        Field(
            json_schema_extra={"translation": "Startzeit"},
            description="Time of start of work in the format hh:mm", 
        ),
    ]
    arbeitet_bis: Annotated[
        Optional[str],
        PlainValidator(validate_time),
        Field(
            json_schema_extra={"translation": "Endezeit"},
            description="Time of end of work in the format hh:mm",
        ),
    ]

    gesamtlohn_euro: float = Field(
        json_schema_extra={"translation": "Lohn"},
        description="Total positive salary amount in euros as a float.",
    )
    tätigkeiten: Optional[str] = Field(
        json_schema_extra={"translation": "Tätigkeit"},
        description="The work activities as written in the segment.",
    )

    schüler_einwilligung: bool = Field(
        json_schema_extra={"translation": "Einwilligung"},
        description="Indicates whether the displayed checkbox for agreement (Einwilligung) has been marked (checked) on the form.",
    )

    @field_validator("*", mode="before")
    def clean_strings(cls, value):
        if isinstance(value, str):
            return value.strip().replace("\n", "")
        return value
