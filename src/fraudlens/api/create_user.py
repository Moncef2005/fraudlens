"""Cree un utilisateur depuis la ligne de commande (le mot de passe est demande sans s'afficher).

Usage :
    python -m fraudlens.api.create_user sara --role analyst
    python -m fraudlens.api.create_user moncef --role admin
Utilise la base indiquee par DATABASE_URL (la meme que l'API).
"""
import argparse
import getpass
import re
import sys

from sqlalchemy import select

from fraudlens.api.auth import hash_password
from fraudlens.api.db import Base, User, make_engine, make_session_factory


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Creer un utilisateur FraudLens")
    p.add_argument("username")
    p.add_argument("--role", choices=["analyst", "admin"], default="analyst")
    args = p.parse_args(argv)
    name = args.username.lower()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", name):
        sys.exit("Nom invalide : 3 a 32 caracteres (lettres, chiffres, _ . -).")
    password = getpass.getpass("Mot de passe (8 caracteres minimum) : ")
    if len(password) < 8:
        sys.exit("Mot de passe trop court (8 caracteres minimum).")
    if password != getpass.getpass("Confirmer le mot de passe : "):
        sys.exit("Les deux mots de passe different.")
    engine = make_engine()
    Base.metadata.create_all(engine)
    with make_session_factory(engine)() as session:
        if session.scalars(select(User).where(User.username == name)).first() is not None:
            sys.exit(f"L'utilisateur {name} existe deja.")
        session.add(User(username=name, password_hash=hash_password(password), role=args.role))
        session.commit()
    print(f"Utilisateur {name} cree (role : {args.role}).")


if __name__ == "__main__":
    main()
