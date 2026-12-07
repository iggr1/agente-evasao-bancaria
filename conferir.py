"""Gabarito local, sem acesso ao Gemini."""
import argparse
import json

from dominio import Banco, FEATURES

EXEMPLO = dict(CreditScore=650, Geography="Germany", Gender="Female", Age=45, Tenure=5,
               Balance=100000, NumOfProducts=2, HasCrCard=1, IsActiveMember=0, EstimatedSalary=80000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--consulta", type=json.loads, help="Plano JSON de estatística")
    grupo.add_argument("--perfil", type=json.loads, help="Perfil JSON")
    grupo.add_argument("--exemplo", action="store_true", help="Calcula a previsão do perfil de demonstração")
    args = parser.parse_args()
    banco = Banco()
    if args.consulta:
        print(*banco.estatistica(args.consulta), sep="\n")
    elif args.perfil or args.exemplo:
        perfil, erros, alertas = banco.validar(EXEMPLO if args.exemplo else args.perfil)
        faltam = [c for c in FEATURES if c not in perfil]
        if erros or faltam:
            parser.error(" ".join(erros) + " Campos faltantes: " + ", ".join(faltam))
        print(*banco.prever(perfil, alertas), sep="\n")
    else:
        print("Ponte conferida nas cinco amostras do treino.")
        print(banco.resumo(banco.df))
        print(banco.desempenho())
