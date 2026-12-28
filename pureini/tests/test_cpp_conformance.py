"""Decode fixtures produced by the CloudINI C++ reference."""

import base64
import hashlib
import math
import struct

import pytest
from pureini import (
    CompressionOption,
    EncodingInfo,
    EncodingOptions,
    FieldType,
    PointcloudDecoder,
    PointcloudEncoder,
    PointField,
)
from pureini._pureini import HeaderEncoding, encode_header

_CPP_ZSTD_FIXTURES = {
    3: (
        "Q0xPVURJTklfVjAzCnZlcnNpb246IDMKd2lkdGg6IDQwOTcKaGVpZ2h0OiAxCnBvaW50X3N0ZXA6IDQw"
        "CmVuY29kaW5nX29wdDogTE9TU1kKY29tcHJlc3Npb25fb3B0OiBaU1RECmZpZWxkczoKICAtIG5hbWU6"
        "IHgKICAgIG9mZnNldDogMAogICAgdHlwZTogRkxPQVQzMgogICAgcmVzb2x1dGlvbjogMC4wMDEKICAt"
        "IG5hbWU6IHkKICAgIG9mZnNldDogNAogICAgdHlwZTogRkxPQVQzMgogICAgcmVzb2x1dGlvbjogMC4w"
        "MDEKICAtIG5hbWU6IHoKICAgIG9mZnNldDogOAogICAgdHlwZTogRkxPQVQzMgogICAgcmVzb2x1dGlv"
        "bjogMC4wMDEKICAtIG5hbWU6IGkxNgogICAgb2Zmc2V0OiAxMgogICAgdHlwZTogSU5UMTYKICAgIHJl"
        "c29sdXRpb246IG51bGwKICAtIG5hbWU6IHUxNgogICAgb2Zmc2V0OiAxNAogICAgdHlwZTogVUlOVDE2"
        "CiAgICByZXNvbHV0aW9uOiBudWxsCiAgLSBuYW1lOiBpMzIKICAgIG9mZnNldDogMTYKICAgIHR5cGU6"
        "IElOVDMyCiAgICByZXNvbHV0aW9uOiBudWxsCiAgLSBuYW1lOiB1MzIKICAgIG9mZnNldDogMjAKICAg"
        "IHR5cGU6IFVJTlQzMgogICAgcmVzb2x1dGlvbjogbnVsbAogIC0gbmFtZTogaTY0CiAgICBvZmZzZXQ6"
        "IDI0CiAgICB0eXBlOiBJTlQ2NAogICAgcmVzb2x1dGlvbjogbnVsbAogIC0gbmFtZTogdTY0CiAgICBv"
        "ZmZzZXQ6IDMyCiAgICB0eXBlOiBVSU5UNjQKICAgIHJlc29sdXRpb246IG51bGwKAEgDAAAotS/9YAqP"
        "9RkACoXABhDApdAB////P/D/Hzi/lrRVaQBlAGUAbdu2bdu2bdu2bctt27Zt27Zt27Zt27bctm3btm3b"
        "tm3btm3Lbdu2bdu2bdu2bdu23LZt27Zt27Zt27Zty23btm3btm3btm3btty2bdu2bdu2bdu2bctt27Zt"
        "27Zt27Zt27aIkJNARpAEbdu2bdu2bdu2bdty27Zt27Zt27Zt27Ytt23btm3btm3btm3bctu2bdu2bdu2"
        "bdu2Lbdt27Zt27Zt27Zt23Lbtm3btm3btm3bti23bdu2bdu2bdu2bdty27Zt27Zt27Zt27Ytt21t27Zt"
        "27Zt27Zt27bctm3btm3btm3btm3Lbdu2bdu2bdu2bdu23LZt27Zt27Zt27Zty23btm3btm3btm3btty2"
        "bdu2bdu2bdu2bctt27Zt27Zt27Zt27bctm3btm3btm3btm3LbRFh27Zt27Zt27Zt27Ytt23btm3btm3b"
        "tm3bctu2bdu2bdu2bdu2Lbdt27Zt27Zt27Zt23Lbtm3btm3btm3bti23bdu2bdu2bdu2bdty27Zt27Zt"
        "27Zt27Ytt23btm3btm3btm3bcogAqBMAfpfN478GE4BAQAV8gX8EgQp/+efff/7/5/8f/eh0fv/n/3/"
        "+/efn6aL6f/7/53v//G+OcTq///P/P//+8/N0Uf0////z/T//m2Oczu//7P+ff//5ebqo/p////n+n//"
        "NMU7n93/+/+fff36eLqr3z///fP/P/+YYp/P7P///8+8/P08X1f/z/z/f/+N/c4zT+f2f///595+fp4vq"
        "//n/n+//+d8c43R+/+f/9/z7z8/TRfX//P/P9//8b45xOr//8/8///7z83RR/T/+/+f7f/43xzid3//5"
        "/59///l5uqj+n///+f6f/80xTs7v//z/z7///DxdVP/P//98/8//5hin8/s////z3X9+ni6q/+f/f77/"
        "539zjNP5/Z////n3n5+ni+r/+X8/3//zvznG6fz+z////PvPz9NF9f/8/8/3//xvjnE6X//n/3/+/efn"
        "6aL6f/7/5/t//jfHOJ3f//n/n39/8/N0Uf0////z/T//m2Oczu///P/Pv/+o/vIRsAvgSzc="
    ),
    5: (
        "Q0xPVURJTklfVjA1CnZlcnNpb246IDUKd2lkdGg6IDQwOTcKaGVpZ2h0OiAxCnBvaW50X3N0ZXA6IDQw"
        "CmVuY29kaW5nX29wdDogTE9TU1kKY29tcHJlc3Npb25fb3B0OiBaU1RECmZpZWxkczoKICAtIG5hbWU6"
        "IHgKICAgIG9mZnNldDogMAogICAgdHlwZTogRkxPQVQzMgogICAgcmVzb2x1dGlvbjogMC4wMDEKICAt"
        "IG5hbWU6IHkKICAgIG9mZnNldDogNAogICAgdHlwZTogRkxPQVQzMgogICAgcmVzb2x1dGlvbjogMC4w"
        "MDEKICAtIG5hbWU6IHoKICAgIG9mZnNldDogOAogICAgdHlwZTogRkxPQVQzMgogICAgcmVzb2x1dGlv"
        "bjogMC4wMDEKICAtIG5hbWU6IGkxNgogICAgb2Zmc2V0OiAxMgogICAgdHlwZTogSU5UMTYKICAgIHJl"
        "c29sdXRpb246IG51bGwKICAtIG5hbWU6IHUxNgogICAgb2Zmc2V0OiAxNAogICAgdHlwZTogVUlOVDE2"
        "CiAgICByZXNvbHV0aW9uOiBudWxsCiAgLSBuYW1lOiBpMzIKICAgIG9mZnNldDogMTYKICAgIHR5cGU6"
        "IElOVDMyCiAgICByZXNvbHV0aW9uOiBudWxsCiAgLSBuYW1lOiB1MzIKICAgIG9mZnNldDogMjAKICAg"
        "IHR5cGU6IFVJTlQzMgogICAgcmVzb2x1dGlvbjogbnVsbAogIC0gbmFtZTogaTY0CiAgICBvZmZzZXQ6"
        "IDI0CiAgICB0eXBlOiBJTlQ2NAogICAgcmVzb2x1dGlvbjogbnVsbAogIC0gbmFtZTogdTY0CiAgICBv"
        "ZmZzZXQ6IDMyCiAgICB0eXBlOiBVSU5UNjQKICAgIHJlc29sdXRpb246IG51bGwKAFIAAAAotS/9YL4z"
        "RQIAJAMBAdEPAwEBAgAAAAEBA4AgAQQAAAABAAIAAwDkAANAAAAAAYABAwEBfweAIApVAQGAIAYAIIuW"
        "PJ/kDLi79OePq9j+k3dG"
    ),
}

# Generated with CloudINI reference commit d202e5255d12519ff1f3db1dac4df3ca0e550ee7.
# FLOAT64 without a resolution exercises the V4 Gorilla lossless codec.
_CPP_V4_FLOAT64_FIXTURE = (
    "Q0xPVURJTklfVjA0CnZlcnNpb246IDQKd2lkdGg6IDEyCmhlaWdodDogMQpwb2ludF9zdGVwOiA4"
    "CmVuY29kaW5nX29wdDogTE9TU0xFU1MKY29tcHJlc3Npb25fb3B0OiBOT05FCmZpZWxkczoKICAt"
    "IG5hbWU6IHZhbHVlCiAgICBvZmZzZXQ6IDAKICAgIHR5cGU6IEZMT0FUNjQKICAgIHJlc29sdXRp"
    "b246IG51bGwKADoAAAAAAAAAAADwPwAzIAB/MAAAAAAHPwAAAAAAAP8PA6cACAAVgAEBAAGDv2+Y"
    "sqQ1SZYaNRlrBA/aZv4B"
)
_CPP_V4_FLOAT64_VALUES = (
    1.0,
    1.0,
    1.5,
    1.5,
    1.5000000000000002,
    2.0,
    -3.25,
    -3.25,
    0.0,
    -0.0,
    1e100,
    1e-100,
)

# Generated with the CloudINI C++ 0.5.0 reference, commit
# 8a5da14ae15367cc09e0ac8c5a66afb44f390110.
# An 8 x 64 scan, see the test, encoded by Cloudini 1.6.0 with its lidar model.
_CPP_V7_FIXTURE = (
    "Q0xPVURJTklfVjA3CnZlcnNpb246IDcKd2lkdGg6IDY0CmhlaWdodDogOApwb2ludF9zdGVwOiAxMgpl"
    "bmNvZGluZ19vcHQ6IExPU1NZCmNvbXByZXNzaW9uX29wdDogWlNURApmaWVsZHM6CiAgLSBuYW1lOiB4"
    "CiAgICBvZmZzZXQ6IDAKICAgIHR5cGU6IEZMT0FUMzIKICAgIHJlc29sdXRpb246IDAuMDAxCiAgLSBu"
    "YW1lOiB5CiAgICBvZmZzZXQ6IDQKICAgIHR5cGU6IEZMT0FUMzIKICAgIHJlc29sdXRpb246IDAuMDAx"
    "CiAgLSBuYW1lOiB6CiAgICBvZmZzZXQ6IDgKICAgIHR5cGU6IEZMT0FUMzIKICAgIHJlc29sdXRpb246"
    "IDAuMDAxCgAWAgAAKLUv/WCsAzAAAAIBQAAAAYQCACQEQAgMAAQGAQXd////fwHrovEPAeyV9QGF2/cP"
    "AZCJuAGlqPwPAZrneoeK/w8Bkrc9gYCAEAEBk7c9m+d6kYm4Ab0EBABSyQjqBmK2ZQ2U9AgAQksnK4BH"
    "6ZojBgARM0QGiIiIrAMSM1Do7r/BT10dMBJZ1oiMyMArpST7PnunlAPvb78pXSn/dd27r/+7dv3W9tv+"
    "fd8aOVBkPY6JkgCTHAM9aZCZU2gVBWGFFyqiWW4hNXmAn2uwSRpI/LIcEAQ32ckObiDIcjyTSAVscg38"
    "ZEJirqFZ1IMXViiHVjmGvCQCeo7BJIkgumY9oAhyMqAUgDsgYIJhrNYDgwmAB/ZCPEBg5ksisJxbGhR+"
    "0d/AgIDyJjQNuCBkGljAqdxAxfGMjbnFhDc+odcGcxDY4EDfgOL0WjCx6oJfoC48r7RFzgFAGfYehwlc"
    "/MS7RdgDrYSgLxz5iieQH76F6zRFK7Hxf22QhJGBieI8oNi+12LkDFwEACQDDQ0MDQ0KDQ0NDQ4QDQ0E"
    "DRAMDQ0ODQ4NDA0MDRAQDQ4MCg0KDgwKDQ0QDRAOCgwN"
    "DAopIMACG5J5H8yBXMPAQB7y4DQoFKADdsCJ"
    "EuCQbQQLrr1HgUQS2FXgMQFNwabsyHAF2+riHd/IJQChl+mPKGDQPXIUuqEMkIKbYcWIdcDvCGqcbcTC"
    "WgIJAAAA"
)
_CPP_V2_FIXTURE = (
    "Q0xPVURJTklfVjAyDAAAAAEAAAAOAAAAAQAEAAEAeAAAAAAHbxKDOgEAeQQAAAAHbxKDOgEA"
    "eggAAAAHbxKDOgQAcmluZwwAAAAEAACAvwEB0Q8BAwQDAwMEAwMDBAMDAwQDBgMEAwMDBAMD"
    "AwQDAwMEAwYDBAMDAwQDAwMEAwM="
)

# Generated with the CloudINI C++ 1.5.1 reference, commit
# 02984ecc5b5b6ffcef84e569dd02c98c949b5b71: one fixture per geometry predictor, two of them with a
# mask of invalid points, and the SHA-256 of the points that the reference decodes.
_CPP_V6_FIXTURES = {
    "previous": (
        (
            "Q0xPVURJTklfVjA2CnZlcnNpb246IDYKd2lkdGg6IDE1MApoZWlnaHQ6IDEKcG9pbnRfc3RlcDog"
            "MTkKZW5jb2Rpbmdfb3B0OiBMT1NTWQpjb21wcmVzc2lvbl9vcHQ6IFpTVEQKZmllbGRzOgogIC0g"
            "bmFtZTogeAogICAgb2Zmc2V0OiAwCiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAw"
            "LjAwMQogIC0gbmFtZTogeQogICAgb2Zmc2V0OiA0CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNv"
            "bHV0aW9uOiAwLjAwMQogIC0gbmFtZTogegogICAgb2Zmc2V0OiA4CiAgICB0eXBlOiBGTE9BVDMy"
            "CiAgICByZXNvbHV0aW9uOiAwLjAwMQogIC0gbmFtZTogaW50ZW5zaXR5CiAgICBvZmZzZXQ6IDEy"
            "CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAwLjAxCiAgLSBuYW1lOiByaW5nCiAg"
            "ICBvZmZzZXQ6IDE2CiAgICB0eXBlOiBVSU5UMTYKICAgIHJlc29sdXRpb246IG51bGwKICAtIG5h"
            "bWU6IGZsYWdzCiAgICBvZmZzZXQ6IDE4CiAgICB0eXBlOiBVSU5UOAogICAgcmVzb2x1dGlvbjog"
            "bnVsbAoA6wQAACi1L/1gmgVAAAABAAIArQPpAiQNANYaaEUQcasD/ovCxRnXT8YqrmvRajL91O7Y"
            "0ggeusOEev8QZ8d29Ry++B1qihMOSgwBCgCIAACKAEUHkWLGjhdG9MzI1pJM0gxVAFUAVwAlzCV5"
            "P7YeGzWSnyR0FVD1YrtG7bn1nrS/AMLkiMKAXSjpR/i+lFkosJZS6SXeg+1AdtTrT2bNyFYM01uu"
            "Qx68si3CYeyW7YPIrgpQAYxSxzZx3mwU/1Gtj8wxrMfmaMYKN456AbJckaAGNJwzlob9FfOysL4K"
            "d33AnMTxU8bgdxEpj/kZTurU3RXY/Xyf4vMSITxi7ZDNlQOz2vamKoKQ0tKKBWpRU7xh9I2ifAkj"
            "ThGviDlKZmnwOpRvh+MiwA5SgYpXxj7xAIycbfJcWqzKoGVa3wRDdel7+CCwXTg+KsTpnQ5z2qqG"
            "1yApPkFxiki52HQL7mq0qsS1iHtNeCeMAh1dk8jcFLZovKaMi4iYRGJR6SdSiyXfFP2Gdit8A9ju"
            "thueCdoF7IVRYghhg0yXaHf7DvlyYL0zPyTUJmuLRqfBYlBm0GEZaNsAvUMK6ByADZIGAKwKAJQU"
            "kDXY0QHhqQSQ1we50QmwmAXwjAiJ6wmp1AcAoNgG8MMD4M0Csf4BwBvBlASwpQSR9QLI0gOB7wPg"
            "mwK5duCuBJA6wZEKuI0FmccCsf4B+PcCsO8B2aQBuZwFuNUBsJsEuP4EudgK2LkEANg2ka0BwMcC"
            "icUF8OYD6ccCkIMF8K0CsaMD+M4EqcoCgYIGiE+wiALxzgGQiQjx9wTghQbptwSxwAXItgSA5gGx"
            "sAfgjgPAwQT41wHJvggAuDDIywKIT8mMA+iNA9HfBdi5BIltgbYC0LQGiRjhP/Bv+ZsBmP4CseUB"
            "6asI6PQH6aQCsR3h1QbglQnBFvHlBfiUCumMBdjbAQCpiASo2ASJnAeo+gGImgGwoQLBigTQ4wfZ"
            "hgvY8QexkAHpygG5mwLY6gGY7AjR8gegeYDgA+lcoCTJygTI9wTJnAvwwAQEFAAFSkDniY8B5AwA"
            "xhpmRCBxmwPPxArfdNQtdGeaCg5ah3imQzb7uhjdGQhoTQ9azEWPoZsoNxZD9748UWABbNWQAHIE"
            "XAISSAMIWSB81I3IlKYSVABTAFIAIJ8h5Cq6N414Q4aCjAcyD7FxEtFbnAhsTVrXmJ6jViihJq1l"
            "0llQZ5PwaIz6NsrXLnah8YkKW7J1dM+BbmGsTHQUhIm5LhMqxjYo2StbRucdskthzSLEF1iZOirB"
            "/uZePFm/+LyJx0DsEZqHIdwBLRg+9zTNOf07/0R3Me+Ttv5weg/XpYy7EScRucKnbaaAY859k+sS"
            "25NOACVh78g05+SU0QLQTwIuEt/DUa66CA6uI1ySYVD5pK1Tla6MrBoYNZkYW4VgjgJbQ0ivbRph"
            "p5gPLo9wE4zO+X6G5qXNS5sFdAU4WQaVLfr4Iw1Y92z8RukcLhUzmjoDj9kCH8a0D/EpjChKSC+Q"
            "HpZ2TuuG7+E+xAGZg9BRlN4hW8T4KzYWnQI+VYpr3dDaYTqMkTtoHlWr6qbLU1hvKoKNRcbq9CoI"
            "F3vAfsXSquJx9XcDABwBAEgBAfkKAPEVqJEKAKCDAAkOTshXEhyoE4AHQRUEO7CM0eCIVAAAGAAB"
            "AgEAECk3BCkAAAEBAAAA"
        ),
        "6b19a4fb12efe203b49c44bab3c9d198743a0c971cc01fa8b0838b403d669c95",
    ),
    "lag": (
        (
            "Q0xPVURJTklfVjA2CnZlcnNpb246IDYKd2lkdGg6IDIwMApoZWlnaHQ6IDEKcG9pbnRfc3RlcDog"
            "MTkKZW5jb2Rpbmdfb3B0OiBMT1NTWQpjb21wcmVzc2lvbl9vcHQ6IFpTVEQKZmllbGRzOgogIC0g"
            "bmFtZTogeAogICAgb2Zmc2V0OiAwCiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAw"
            "LjAwMQogIC0gbmFtZTogeQogICAgb2Zmc2V0OiA0CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNv"
            "bHV0aW9uOiAwLjAwMQogIC0gbmFtZTogegogICAgb2Zmc2V0OiA4CiAgICB0eXBlOiBGTE9BVDMy"
            "CiAgICByZXNvbHV0aW9uOiAwLjAwMQogIC0gbmFtZTogaW50ZW5zaXR5CiAgICBvZmZzZXQ6IDEy"
            "CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAwLjAxCiAgLSBuYW1lOiByaW5nCiAg"
            "ICBvZmZzZXQ6IDE2CiAgICB0eXBlOiBVSU5UMTYKICAgIHJlc29sdXRpb246IG51bGwKICAtIG5h"
            "bWU6IGZsYWdzCiAgICBvZmZzZXQ6IDE4CiAgICB0eXBlOiBVSU5UOAogICAgcmVzb2x1dGlvbjog"
            "bnVsbAoAqgAAACi1L/1g5ANAAAABAV0A1wHSAfQAAFDRD0euA0cL6gMLBwCw6gSBOLjhUAVFKwFA"
            "GxgYAjQBAIDRDykV/AIpFegCFSmRAxQBCADCFArkHnKKAZkd/JQAQAIgKXZErAAAYNEPCwsLCygf"
            "HxQUFAIAA6SaMBUj9AAAMAEB+QqokQkAByeABg5OAA0QmAA0cKBOIFSIsx0RVAAAGAABAgEAQik3"
            "BCkAAAEBAAAA"
        ),
        "e439e2c7081cdb981bbd440d7c62d6f997625978cb2cd40bd70c711a27a161c5",
    ),
    "median": (
        (
            "Q0xPVURJTklfVjA2CnZlcnNpb246IDYKd2lkdGg6IDE1MApoZWlnaHQ6IDEKcG9pbnRfc3RlcDog"
            "MTkKZW5jb2Rpbmdfb3B0OiBMT1NTWQpjb21wcmVzc2lvbl9vcHQ6IFpTVEQKZmllbGRzOgogIC0g"
            "bmFtZTogeAogICAgb2Zmc2V0OiAwCiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAw"
            "LjAwMQogIC0gbmFtZTogeQogICAgb2Zmc2V0OiA0CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNv"
            "bHV0aW9uOiAwLjAwMQogIC0gbmFtZTogegogICAgb2Zmc2V0OiA4CiAgICB0eXBlOiBGTE9BVDMy"
            "CiAgICByZXNvbHV0aW9uOiAwLjAwMQogIC0gbmFtZTogaW50ZW5zaXR5CiAgICBvZmZzZXQ6IDEy"
            "CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAwLjAxCiAgLSBuYW1lOiByaW5nCiAg"
            "ICBvZmZzZXQ6IDE2CiAgICB0eXBlOiBVSU5UMTYKICAgIHJlc29sdXRpb246IG51bGwKICAtIG5h"
            "bWU6IGZsYWdzCiAgICBvZmZzZXQ6IDE4CiAgICB0eXBlOiBVSU5UOAogICAgcmVzb2x1dGlvbjog"
            "bnVsbAoAGAEAACi1L/1gWwK8AACIAQIOAf8B/P//H8D//z+CAXsBACzKF1QCANQC0Q9HrgODAQEB"
            "ARRHrgNHRxQBAQEUARQBgwEBAeEDrgNHFAFHFIMUAQEBAQEBCwBED6Bwx2oBBAGiGvhngUJ9AM0D"
            "QeAeBjcE9AEA4NEPKRVkFRUV6AL8AikVmQIVFRUB/PwCKfwCFRUOAGBGCwSK2tfVCD9HgQE1E4hq"
            "sBQGIBMugUrDLII0OCKkAQDw0Q8LCwsLKAsLCwopKAEBCygLCwEpKAEBCygKCwEKCQCgIogMnkVK"
            "IDDcswzcgJIPD6UO1AAAMAEB+QqokQcAARNAAwQmAA0cqBMIFeJsRwRUAAAYAAECAQAQKTcEKQAA"
            "AQEAAAA="
        ),
        "98f04053f63308c32e3a248d60fc5284ea77660a6a72fc89831fb9791a30b5fe",
    ),
    "median-large-values": (
        (
            "Q0xPVURJTklfVjA2CnZlcnNpb246IDYKd2lkdGg6IDE1MApoZWlnaHQ6IDEKcG9pbnRfc3RlcDog"
            "MTkKZW5jb2Rpbmdfb3B0OiBMT1NTWQpjb21wcmVzc2lvbl9vcHQ6IFpTVEQKZmllbGRzOgogIC0g"
            "bmFtZTogeAogICAgb2Zmc2V0OiAwCiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAw"
            "LjAwMQogIC0gbmFtZTogeQogICAgb2Zmc2V0OiA0CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNv"
            "bHV0aW9uOiAwLjAwMQogIC0gbmFtZTogegogICAgb2Zmc2V0OiA4CiAgICB0eXBlOiBGTE9BVDMy"
            "CiAgICByZXNvbHV0aW9uOiAwLjAwMQogIC0gbmFtZTogaW50ZW5zaXR5CiAgICBvZmZzZXQ6IDEy"
            "CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAwLjAxCiAgLSBuYW1lOiByaW5nCiAg"
            "ICBvZmZzZXQ6IDE2CiAgICB0eXBlOiBVSU5UMTYKICAgIHJlc29sdXRpb246IG51bGwKICAtIG5h"
            "bWU6IGZsYWdzCiAgICBvZmZzZXQ6IDE4CiAgICB0eXBlOiBVSU5UOAogICAgcmVzb2x1dGlvbjog"
            "bnVsbAoAxwAAACi1L/1guQRAAAABAg4A+gHFA6wBAKj955ImgfOqAYDnmQgBgOowAYHwkwkMAJbw"
            "AMwDvDpwtABCeADmAV4VlIUAIIS77k+GDDouRAEAkNRhgeowgN6fB4HqMNRhgeowAQcA9z1QIFIk"
            "ASO6lBl0o0kN7QsmCOwAAFi1GIDUYQEBAYHUYQYAZxaqZHoAA7CMoRciXysI1AAAMAEB+QqokQcA"
            "ARNAAwQmAA0cqBMIFeJsRwRUAAAYAAECAQAQKTcEKQAAAQEAAAA="
        ),
        "78ff0d59a13d9ede12f7c2a3a81fa195868512a8bd6dc723f9e6a9708d939938",
    ),
    "second-order": (
        (
            "Q0xPVURJTklfVjA2CnZlcnNpb246IDYKd2lkdGg6IDE1MApoZWlnaHQ6IDEKcG9pbnRfc3RlcDog"
            "MTkKZW5jb2Rpbmdfb3B0OiBMT1NTWQpjb21wcmVzc2lvbl9vcHQ6IFpTVEQKZmllbGRzOgogIC0g"
            "bmFtZTogeAogICAgb2Zmc2V0OiAwCiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAw"
            "LjAwMQogIC0gbmFtZTogeQogICAgb2Zmc2V0OiA0CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNv"
            "bHV0aW9uOiAwLjAwMQogIC0gbmFtZTogegogICAgb2Zmc2V0OiA4CiAgICB0eXBlOiBGTE9BVDMy"
            "CiAgICByZXNvbHV0aW9uOiAwLjAwMQogIC0gbmFtZTogaW50ZW5zaXR5CiAgICBvZmZzZXQ6IDEy"
            "CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAwLjAxCiAgLSBuYW1lOiByaW5nCiAg"
            "ICBvZmZzZXQ6IDE2CiAgICB0eXBlOiBVSU5UMTYKICAgIHJlc29sdXRpb246IG51bGwKICAtIG5h"
            "bWU6IGZsYWdzCiAgICBvZmZzZXQ6IDE4CiAgICB0eXBlOiBVSU5UOAogICAgcmVzb2x1dGlvbjog"
            "bnVsbAoA5QAAACi1L/1gBAPEAACQAQMCAv8B/P//H8D//z+UAewBAQAsyhdMAQCY0Q+ZEQHxqwHY"
            "mgGo7wOp7wMBAQkAYAHYAHwAZBBqBqMkALABvDA4LWQBAIjRD9EP0JFOwD6Y8gGZ8gHRDwsAARMA"
            "BwEJgIapGNiKAoBBTV5gAzVl8uG0PAEAYNEP9YknlCOYdZl1AQsAoAJ4ASQAOPDZgVAMoIEWTGCA"
            "1iBkxBoC1AAAMAEB+QqokQcAARNAAwQmAA0cqBMIFeJsRwRUAAAYAAECAQAQKTcEjQAAWAMKAAAA"
            "AQEDHz4VAQDLDgk="
        ),
        "9fcfaa24f565126aa7a14c465de3c203fb1cba08be2a2ec55c86b61cd509c777",
    ),
    "raw": (
        (
            "Q0xPVURJTklfVjA2CnZlcnNpb246IDYKd2lkdGg6IDE1MApoZWlnaHQ6IDEKcG9pbnRfc3RlcDog"
            "MTkKZW5jb2Rpbmdfb3B0OiBMT1NTWQpjb21wcmVzc2lvbl9vcHQ6IFpTVEQKZmllbGRzOgogIC0g"
            "bmFtZTogeAogICAgb2Zmc2V0OiAwCiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAw"
            "LjAwMQogIC0gbmFtZTogeQogICAgb2Zmc2V0OiA0CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNv"
            "bHV0aW9uOiAwLjAwMQogIC0gbmFtZTogegogICAgb2Zmc2V0OiA4CiAgICB0eXBlOiBGTE9BVDMy"
            "CiAgICByZXNvbHV0aW9uOiAwLjAwMQogIC0gbmFtZTogaW50ZW5zaXR5CiAgICBvZmZzZXQ6IDEy"
            "CiAgICB0eXBlOiBGTE9BVDMyCiAgICByZXNvbHV0aW9uOiAwLjAxCiAgLSBuYW1lOiByaW5nCiAg"
            "ICBvZmZzZXQ6IDE2CiAgICB0eXBlOiBVSU5UMTYKICAgIHJlc29sdXRpb246IG51bGwKICAtIG5h"
            "bWU6IGZsYWdzCiAgICBvZmZzZXQ6IDE4CiAgICB0eXBlOiBVSU5UOAogICAgcmVzb2x1dGlvbjog"
            "bnVsbAoAoAEAACi1L/1g2gcIAAAAjAYAhAzK8klxnjhmcTk/gXEkYo9xDoWdcfinq3Hjyrlxze3H"
            "caUuYnF5dH5xJ12NcRGAm3H7oqlx5sW3cdDoxXGrJF5xf2p6cSpYi3EUe5lx/52ncenAtXHT48Nx"
            "sRpacYZgdnEtU4lxF3aXcQKZpXHsu7Nx1t7BcbcQVnGMVnJxME6HcRpxlXEFlKNx77axcdnZv3G9"
            "BlJxkkxucTNJhXEebJNxCI+hcfKxr3Hc1L1xxPxNcZhCanE2RINxIWeRcQuKn3H1rK1x4M+7cQEA"
            "yMalaqSkAwAUBMrySaUuYn9qenEzSYUhZ5EOhZ37oqnpwLWlLmJxmEJqOT+BJ12NFHuZApml77ax"
            "sRpajFZyM0mFIWeRDoWd+6KpFAC1I6MAkAFugDaADHADtAFkgBugDSDjqhtfRDMDRMby3hjfNvaX"
            "jAly5n21cUAQQ6wAAEjK8km9BlKxGloDQANCbtYSuS0g5NQAADABAfkKqJEHAAETQAMEJgANHKgT"
            "CBXibEcEVAAAGAABAgEAECk3BCkAAAEBAAAA"
        ),
        "03900cf99e61e65ff2aac9e695d2cd044dbfdccb8fb844e95b6586eaf6379d51",
    ),
}


def _expected_point(index: int) -> tuple[float, float, float, int, int, int, int, int, int]:
    return (
        index * 0.001,
        0.0,
        1.0,
        index % 10_000,
        index % 4,
        index // 128,
        index * 3,
        -index * 5,
        42,
    )


def _v2_source() -> bytes:
    return b"".join(
        struct.pack("<fffH", index * 0.001, -index * 0.002, 1.0 + index * 0.001, index % 4)
        for index in range(12)
    )


def test_decode_cpp_v2_reference_fixture():
    decoded, info = PointcloudDecoder().decode(base64.b64decode(_CPP_V2_FIXTURE))

    assert info.version == 2
    for index, point in enumerate(struct.iter_unpack("<fffH", decoded)):
        expected = struct.unpack_from("<fffH", _v2_source(), index * 14)
        assert point[:3] == pytest.approx(expected[:3], abs=0.00051)
        assert point[3] == expected[3]


def test_encode_v2_is_rejected():
    _, info = PointcloudDecoder().decode(base64.b64decode(_CPP_V2_FIXTURE))

    with pytest.raises(RuntimeError, match="Cannot write CloudINI version 2"):
        PointcloudEncoder(info).encode(_v2_source())


@pytest.mark.parametrize(("version", "fixture"), _CPP_ZSTD_FIXTURES.items())
def test_decode_cpp_reference_zstd_fixture(version: int, fixture: str):
    decoded, info = PointcloudDecoder().decode(base64.b64decode(fixture))

    assert info.version == version
    assert info.width == 4097
    for index, point in enumerate(struct.iter_unpack("<fffhHiIqQ", decoded)):
        expected = _expected_point(index)
        assert point[:3] == pytest.approx(expected[:3], abs=0.00051)
        assert point[3:] == expected[3:]


@pytest.mark.parametrize(("version", "fixture"), _CPP_ZSTD_FIXTURES.items())
def test_encode_decodes_like_cpp_reference_zstd_fixture(version: int, fixture: str):
    expected, info = PointcloudDecoder().decode(base64.b64decode(fixture))
    source = b"".join(
        struct.pack("<fffhHiIqQ", *_expected_point(index)) for index in range(info.width)
    )

    decoded, _ = PointcloudDecoder().decode(PointcloudEncoder(info).encode(source))

    assert info.version == version
    assert decoded == expected


def test_decode_cpp_reference_v4_float64_fixture():
    decoded, info = PointcloudDecoder().decode(base64.b64decode(_CPP_V4_FLOAT64_FIXTURE))

    assert info.version == 4
    assert info.width == len(_CPP_V4_FLOAT64_VALUES)
    assert decoded == struct.pack("<12d", *_CPP_V4_FLOAT64_VALUES)


def test_encode_matches_cpp_reference_v4_float64_fixture():
    reference = base64.b64decode(_CPP_V4_FLOAT64_FIXTURE)
    source, info = PointcloudDecoder().decode(reference)

    assert PointcloudEncoder(info).encode(source) == reference


@pytest.mark.parametrize(("fixture", "digest"), _CPP_V6_FIXTURES.values(), ids=_CPP_V6_FIXTURES)
def test_decode_cpp_reference_v6_fixture(fixture: str, digest: str):
    decoded, info = PointcloudDecoder().decode(base64.b64decode(fixture))

    assert info.version == 6
    assert len(decoded) == info.width * info.point_step
    assert hashlib.sha256(decoded).hexdigest() == digest


@pytest.mark.parametrize("fixture", [f for f, _ in _CPP_V6_FIXTURES.values()], ids=_CPP_V6_FIXTURES)
def test_encode_matches_cpp_reference_v6_fixture(fixture: str):
    reference = base64.b64decode(fixture)
    # Decoded points quantize to the values that they were decoded from.
    source, info = PointcloudDecoder().decode(reference)

    assert PointcloudEncoder(info).encode(source) == reference


def _v6_info(
    *fields: PointField,
    width: int,
    height: int = 1,
    compression: CompressionOption = CompressionOption.NONE,
) -> EncodingInfo:
    xyz = [PointField(name, index * 4, FieldType.FLOAT32, 0.5) for index, name in enumerate("xyz")]
    return EncodingInfo(
        fields=[*xyz, *fields],
        width=width,
        height=height,
        point_step=12 + sum(4 for _ in fields),
        encoding_opt=EncodingOptions.LOSSY,
        compression_opt=compression,
        version=6,
    )


def test_encode_v6_organized_cloud_predicts_from_the_row_above():
    width, height = 16, 8
    row = [(1 + index * 37 % 50, index * 11 % 23, index * 29 % 31) for index in range(width)]
    source = b"".join(struct.pack("<3f", *point) for point in row * height)

    encoded = PointcloudEncoder(_v6_info(width=width, height=height)).encode(source)

    chunk = encoded[encoded.index(b"\0") + 5 :]
    assert tuple(chunk[:4]) == (1, _LAG, width, 0)
    assert PointcloudDecoder().decode(encoded)[0] == source


@pytest.mark.parametrize("compression", list(CompressionOption))
@pytest.mark.parametrize("value", [1.0, 5e6, 1e30, math.inf, math.nan])
def test_encode_v6_round_trips_every_float_range(compression: CompressionOption, value: float):
    width = 300
    intensity = PointField("intensity", 12, FieldType.FLOAT32, 0.5)
    points = [(index * 0.5, value, -index, value) for index in range(width)]
    source = b"".join(struct.pack("<4f", *point) for point in points)
    info = _v6_info(intensity, width=width, compression=compression)

    decoded, _ = PointcloudDecoder().decode(PointcloudEncoder(info).encode(source))

    # All values are multiples of the resolution.
    assert list(struct.unpack(f"<{4 * width}f", decoded)) == pytest.approx(
        struct.unpack(f"<{4 * width}f", source), rel=0, abs=0, nan_ok=True
    )


def test_encode_v6_without_lossy_xyz_uses_v5_layout():
    fields = [PointField("ring", 0, FieldType.UINT16, None)]
    source = struct.pack("<100H", *range(100))

    def encode(version: int) -> bytes:
        info = EncodingInfo(
            fields=fields,
            width=100,
            height=1,
            point_step=2,
            encoding_opt=EncodingOptions.LOSSY,
            compression_opt=CompressionOption.NONE,
            version=version,
        )
        return PointcloudEncoder(info).encode(source)

    v5, v6 = encode(5), encode(6)

    assert v6[v6.index(b"\0") :] == v5[v5.index(b"\0") :]
    assert PointcloudDecoder().decode(v6)[0] == source


def test_encode_v6_empty_cloud():
    encoded = PointcloudEncoder(_v6_info(width=0)).encode(b"")

    assert PointcloudDecoder().decode(encoded)[0] == b""


_PREVIOUS, _LAG, _MEDIAN, _SECOND_ORDER = range(4)


def _v6_message(chunk: bytes, width: int) -> bytes:
    header = f"CLOUDINI_V06\nversion: 6\nwidth: {width}\nheight: 1\npoint_step: 12\n"
    header += "encoding_opt: LOSSY\ncompression_opt: NONE\nfields:\n"
    for index, name in enumerate("xyz"):
        header += f"  - name: {name}\n    offset: {index * 4}\n"
        header += "    type: FLOAT32\n    resolution: 0.5\n"
    return header.encode() + b"\0" + struct.pack("<I", len(chunk)) + chunk


def _v6_geometry(
    *streams: bytes, predictor: int = _PREVIOUS, lag: int = 1, mask: bytes = b"\0"
) -> bytes:
    x, y, z = streams
    return bytes([1, predictor, lag]) + mask + bytes([len(x), len(y)]) + x + y + z


@pytest.mark.parametrize(
    ("predictor", "lag", "expected"),
    [
        (_PREVIOUS, 0, [1, 2, 3, 4]),
        (_LAG, 2, [1, 2, 2, 3]),
        (_MEDIAN, 2, [1, 2, 3, 4]),
        (_SECOND_ORDER, 0, [1, 2, 4, 7]),
    ],
)
def test_decode_v6_predictor(predictor: int, lag: int, expected: list[int]):
    # A varint of 3 is the residual 1, in steps of 0.5.
    chunk = _v6_geometry(*[b"\x03" * 4] * 3, predictor=predictor, lag=lag)

    decoded, _ = PointcloudDecoder().decode(_v6_message(chunk, 4))

    assert list(struct.iter_unpack("<3f", decoded)) == [(value * 0.5,) * 3 for value in expected]


def test_decode_v6_nan_marker_keeps_prediction():
    chunk = _v6_geometry(b"\x03\x00\x03", b"\x03" * 3, b"\x03" * 3)

    decoded, _ = PointcloudDecoder().decode(_v6_message(chunk, 3))

    values = struct.unpack("<9f", decoded)
    assert values[0::3] == pytest.approx([0.5, math.nan, 1.0], nan_ok=True)
    assert values[1::3] == (0.5, 1.0, 1.5)


@pytest.mark.parametrize(("kind", "invalid"), [(1, math.nan), (2, 0.0)])
def test_decode_v6_masked_points_are_not_in_the_streams(kind: int, invalid: float):
    mask = bytes([kind, 0b101])
    chunk = _v6_geometry(*[b"\x03" * 2] * 3, mask=mask)

    decoded, _ = PointcloudDecoder().decode(_v6_message(chunk, 3))

    expected = [0.5] * 3 + [invalid] * 3 + [1.0] * 3
    assert struct.unpack("<9f", decoded) == pytest.approx(expected, nan_ok=True)


def test_decode_v6_values_beyond_int32():
    residual = 1 << 40
    code, stream = residual * 2 + 1, bytearray()
    while code > 0x7F:
        stream.append(code & 0x7F | 0x80)
        code >>= 7
    stream.append(code)

    decoded, _ = PointcloudDecoder().decode(_v6_message(_v6_geometry(*[bytes(stream)] * 3), 1))

    assert struct.unpack("<3f", decoded) == (residual * 0.5,) * 3


def test_decode_cpp_reference_v7_fixture():
    decoded, info = PointcloudDecoder().decode(base64.b64decode(_CPP_V7_FIXTURE))

    assert info.version == 7
    expected = []
    for row in range(8):
        for column in range(64):
            azimuth, elevation = 2 * math.pi * column / 64, (row - 4) * 0.03
            distance = 10 + 3 * math.sin(3 * azimuth)
            horizontal = distance * math.cos(elevation)
            expected += [
                horizontal * math.cos(azimuth),
                horizontal * math.sin(azimuth),
                distance * math.sin(elevation),
            ]
    assert struct.unpack("<1536f", decoded) == pytest.approx(expected, rel=0, abs=0.000502)


def test_encode_v7_is_rejected():
    _, info = PointcloudDecoder().decode(base64.b64decode(_CPP_V7_FIXTURE))

    with pytest.raises(RuntimeError, match="Cannot write CloudINI version 7"):
        PointcloudEncoder(info).encode(bytes(8 * 64 * 12))


@pytest.mark.parametrize(
    ("chunk", "message"),
    [
        (b"", "not enough input data"),
        (b"\x02", "unknown geometry mode"),
        (b"\x00" + bytes(47), "truncated raw column"),
        (_v6_geometry(*[b"\x03" * 4] * 3, predictor=4), "unknown predictor"),
        (_v6_geometry(*[b"\x03" * 4] * 3, predictor=_LAG, lag=0), "lag of 0"),
        (_v6_geometry(*[b"\x03" * 4] * 3, mask=b"\x03"), "unknown mask kind"),
        (_v6_geometry(*[b"\x03" * 4] * 3, mask=b"\x01"), "content|x stream|y stream|varint"),
        (_v6_geometry(b"\x03" * 5, b"\x03" * 4, b"\x03" * 4), "stream sizes do not match"),
        (_v6_geometry(b"\x03" * 3, b"\x03" * 4, b"\x03" * 4), "truncated geometry stream"),
        (_v6_geometry(b"\x03" * 4, b"\x03" * 4, b"\x03" * 3), "truncated geometry stream"),
        (_v6_geometry(*[b"\x03" * 4] * 3) + b"\x03", "trailing bytes"),
    ],
)
def test_decode_v6_malformed_chunk_raises(chunk: bytes, message: str):
    with pytest.raises(RuntimeError, match=message):
        PointcloudDecoder().decode(_v6_message(chunk, 4))


@pytest.mark.parametrize("point_count", [0, 1, 11])
def test_decode_v2_with_missing_points_is_rejected(point_count: int):
    fields = [PointField("ring", 0, FieldType.UINT8), PointField("flags", 1, FieldType.UINT8)]
    info = EncodingInfo(fields, 12, 1, 2, EncodingOptions.LOSSY, CompressionOption.NONE, version=2)
    header = encode_header(info, HeaderEncoding.BINARY)
    points = bytes(range(24))

    decoded, _ = PointcloudDecoder().decode(header + points)
    assert decoded == points
    with pytest.raises(RuntimeError, match="fewer points"):
        PointcloudDecoder().decode(header + points[: point_count * 2])
