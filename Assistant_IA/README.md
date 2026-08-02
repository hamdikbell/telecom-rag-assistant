# 📚 Assistant RAG Télécom

## 📌 Présentation du projet

Ce projet développe un assistant intelligent basé sur une architecture RAG pour exploiter une documentation technique télécom.

L’objectif est de transformer un corpus de documents techniques en une base de connaissances interrogeable, puis de générer des réponses pertinentes à partir de cette documentation.

## 🧩 Fonctionnalités principales
- Extraction de documents PDF
- Nettoyage et préparation du texte
- Chunking du contenu
- Indexation vectorielle avec Chroma
- Recherche de chunks pertinents
- Génération de réponses via LLM
- Interface Streamlit simple et claire
- Gestion robuste des erreurs et fallback

## 🛠️ Structure du projet
- app.py : interface Streamlit
- preprocessing/ : scripts d’extraction, nettoyage, chunking et retrieval
- database/ : gestion des conversations
- utils/ : fonctions utilitaires pour la logique RAG
- tests/ : tests de validation du projet

## ▶️ Lancer l’application
```bash
streamlit run app.py
```

